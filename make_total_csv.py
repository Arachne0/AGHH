import pandas as pd

# 1. Configuration for input files and prefixes
file_configs = {
    "results_MDM_100k_26games_reward_num_steps25_first.csv": "steps25",
    "results_MDM_100k_26games_reward_num_steps80_first.csv": "steps80",
    "results_MDM_100k_26games_reward_num_steps100_first.csv": "steps100"
}

def merge_csv_files(configs, output_name="atari_combined_final.csv"):
    all_dfs = []
    
    for filename, prefix in configs.items():
        try:
            # Read CSV
            df = pd.read_csv(filename)
            if 'Environment' in df.columns:
                df.set_index('Environment', inplace=True)
            
            # Add prefix to columns (e.g., MDM_25 -> steps25_MDM_25)
            df.columns = [f"{prefix}_{col}" for col in df.columns]
            
            all_dfs.append(df)
            print(f"Loaded: {filename}")
            
        except FileNotFoundError:
            print(f"Warning: {filename} not found. Skipping...")

    if not all_dfs:
        print("No files were loaded.")
        return None

    # 2. Merge dataframes horizontally
    combined_df = pd.concat(all_dfs, axis=1)
    
    # 3. Round to 2 decimal places (Round at the 3rd decimal place)
    combined_df = combined_df.round(2)
    
    # 4. Save result
    combined_df.to_csv(output_name)
    print(f"\nSuccessfully merged and rounded into: {output_name}")
    return combined_df

if __name__ == "__main__":
    final_df = merge_csv_files(file_configs)
    
    if final_df is not None:
        print("\n--- Preview (Rounded) ---")
        print(final_df.head())