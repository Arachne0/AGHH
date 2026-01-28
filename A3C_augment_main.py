import argparse
import torch

import numpy as np
from utils import make_envs, take_action, init_obj
from A3C_augment import A3C, feudal_loss
from storage import Storage
from logger import Logger
import wandb
import gym

parser = argparse.ArgumentParser(description='Feudal Nets')
# GENERIC RL/MODEL PARAMETERS
parser.add_argument('--lr', type=float, default=0.0005,
                    help='learning rate')
parser.add_argument('--env-name', type=str, default='FrostbiteNoFrameskip-v4',
                    help='gym environment name')
parser.add_argument('--num-workers', type=int, default=8,
                    help='number of parallel environments to run')
parser.add_argument('--num-steps', type=int, default=100,
                    help='number of steps the agent takes before updating')
parser.add_argument('--max-steps', type=int, default=int(1e5),
                    help='maximum number of training steps in total')
parser.add_argument('--cuda', type=bool, default=True,
                    help='Add cuda')
parser.add_argument('--grad-clip', type=float, default=5.,
                    help='Gradient clipping (recommended).')
parser.add_argument('--entropy-coef', type=float, default=0.01,
                    help='Entropy coefficient to encourage exploration.')
parser.add_argument('--mlp', type=int, default=0,
                    help='toggle to feedforward ML architecture')

# SPECIFIC FEUDALNET PARAMETERS
parser.add_argument('--time-horizon', type=int, default=10,
                    help='Manager horizon (c)')
parser.add_argument('--hidden-dim-manager', type=int, default=256,
                    help='Hidden dim (d)')
parser.add_argument('--hidden-dim-worker', type=int, default=16,
                    help='Hidden dim for worker (k)')
parser.add_argument('--gamma-w', type=float, default=0.95,
                    help="discount factor worker")
parser.add_argument('--gamma-m', type=float, default=0.99,
                    help="discount factor manager")
parser.add_argument('--alpha', type=float, default=0.5,
                    help='Intrinsic reward coefficient in [0, 1]')
parser.add_argument('--eps', type=float, default=int(1e-5),
                    help='Random Gausian goal for exploration')
parser.add_argument('--dilation', type=int, default=10,
                    help='Dilation parameter for manager LSTM.')

# EXPERIMENT RELATED PARAMS
parser.add_argument('--run-name', type=str, default='A3C',
                    help='run name for the logger.')
parser.add_argument('--seed', type=int, default=0,
                    help='reproducibility seed.')

parser.add_argument('--folder',type=str, default='_first')


args = parser.parse_args()

def experiment(args):

    logger = Logger(args.env_name, args.run_name, args)
    cuda_is_available = torch.cuda.is_available() and args.cuda
    device = torch.device("cuda" if cuda_is_available else "cpu")
    args.device = device

    torch.manual_seed(args.seed)
    if cuda_is_available:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    envs = make_envs(args.env_name, args.num_workers)
    feudalnet = A3C(
        num_workers=args.num_workers,
        input_dim=envs.observation_space.shape,
        hidden_dim_manager=args.hidden_dim_manager,
        hidden_dim_worker=args.hidden_dim_worker,
        n_actions=envs.single_action_space.n,
        time_horizon=args.time_horizon,
        dilation=args.dilation,
        device=device,
        mlp=args.mlp,
        args=args)

    optimizer = torch.optim.RMSprop(feudalnet.parameters(), lr=args.lr,
                                    alpha=0.99, eps=1e-5)

    goals, states, masks = feudalnet.init_obj()

    x = envs.reset()
    step = 0
    step_t_ep=0
    while step < args.max_steps:

        # Detaching LSTMs and goals
        feudalnet.repackage_hidden()
        goals = [g.detach() for g in goals]
        storage = Storage(size=args.num_steps,
                          keys=['obs', 'r', 'r_i', 'v_w', 'v_m', 'logp', 'entropy',
                                's_goal_cos', 'mask', 'ret_w', 'ret_m',
                                'adv_m', 'adv_w'])

        for _ in range(args.num_steps):
            action_dist, goals, states, value_m, value_w \
                 = feudalnet(x, goals, states, masks[-1])

            # Take a step, log the info, get the next state
            action, logp, entropy = take_action(action_dist)
            x, reward, done, info = envs.step(action)

            logger.log_episode(info, step)

            mask = torch.FloatTensor(1 - done).unsqueeze(-1).to(args.device)
            masks.pop(0)
            masks.append(mask)

            storage.add({
                'obs': torch.FloatTensor(x).to(device),
                'r': torch.FloatTensor(reward).unsqueeze(-1).to(device),
                'r_i': feudalnet.intrinsic_reward(states, goals, masks),
                'v_w': value_w,
                'v_m': value_m,
                'logp': logp.unsqueeze(-1),
                'entropy': entropy.unsqueeze(-1),
                's_goal_cos': feudalnet.state_goal_cosine(states, goals, masks),
                'm': mask
            })

            for _i in range(len(done)):
                if done[_i]:
                    wandb.log(
                        {"training/episode_reward": info[_i]['returns/episodic_reward'],
                         "training/episode_length": info[_i]['returns/episodic_length']
                         }, step=step)


            step += args.num_workers

        with torch.no_grad():
            *_, next_v_m, next_v_w = feudalnet(
                x, goals, states, mask, save=False)
            next_v_m = next_v_m.detach()
            next_v_w = next_v_w.detach()

        optimizer.zero_grad()
        
            
            
        # 2. 증강된 image로 한 번 더 forward. augment=True로 설정해서 random shift 적용.
        aug_action_dist, aug_goals, aug_states, aug_value_m, aug_value_w = feudalnet(
            x, goals, states, mask, save=False, augment=True
        )
        
        # 3. 증강된 image를 기반으로 s_goal_cos 계산
        aug_s_goal_cos = feudalnet.state_goal_cosine(aug_states, aug_goals, all_masks)
        
        # 4. augmented image를 기반으로 logp, entropy 계산
        aug_logp = aug_action_dist.log_prob(all_actions).unsqueeze(-1)
        aug_entropy = aug_action_dist.entropy().unsqueeze(-1)

        # 5. loss 계산 (원래 이미지로 계산한 값들과 augment된 이미지로 계산한 값들 모두 사용)
        loss, loss_dict = feudal_loss(
            storage, next_v_m, next_v_w, 
            aug_logp, aug_value_m, aug_value_w, aug_entropy, aug_s_goal_cos, args)
        
        # loss, loss_dict = feudal_loss(storage, next_v_m, next_v_w, args)
        wandb.log(loss_dict)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(feudalnet.parameters(), args.grad_clip)
        optimizer.step()
        logger.log_scalars(loss_dict, step)

    envs.close()
    torch.save({
        'model': feudalnet.state_dict(),
        'args': args,
        'processor_mean': feudalnet.preprocessor.rms.mean,
        'optim': optimizer.state_dict()},
        f'100k_challenge/{args.folder}/{args.env_name}_{args.run_name}_steps={step}.pt')


def main(args):
    import gym
    # all_envs = gym.envs.registry.all()
    # noframeskip_v4_no_ram_envs = [env.id for env in all_envs if
    #                               ((env.id.endswith('NoFrameskip-v4')) and ('-ram' not in env.id) and ('Defender' not in env.id))]
    atari_100k_26games = [
        "Alien", "Amidar", "Assault", "Asterix", "BankHeist", "BattleZone",
        "Boxing", "Breakout", "ChopperCommand", "CrazyClimber", "DemonAttack",
        "Freeway", "Frostbite", "Gopher", "Hero", "Jamesbond", "Kangaroo",
        "Krull", "KungFuMaster", "MsPacman", "Pong", "PrivateEye", "Qbert",
        "RoadRunner", "Seaquest", "UpNDown"
    ]
    noframeskip_v4_no_ram_envs = [f"{game}NoFrameskip-v4" for game in atari_100k_26games]
    
    run_name = args.run_name
    for seed in range(len(noframeskip_v4_no_ram_envs)):
        env_name_ = noframeskip_v4_no_ram_envs[seed]
        wandb_name = f"{run_name}_{env_name_}"
        
        wandb.init(project=f"A3C_augmention_100k_training{args.folder}",
                   name=wandb_name,
                   entity="hails",
                   reinit=True,
                   mode="offline",
                   config=args.__dict__
                   )
        args.seed = seed
        args.env_name = env_name_

        experiment(args)
        wandb.finish()


if __name__ == '__main__':
    main(args)