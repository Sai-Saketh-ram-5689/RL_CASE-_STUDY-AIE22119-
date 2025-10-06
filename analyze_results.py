import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from stable_baselines3.common.results_plotter import plot_results
import os
import json

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_progress_data():
    """Load training progress data"""
    progress_file = "results/ppo_missile_command/progress.csv"
    if os.path.exists(progress_file):
        return pd.read_csv(progress_file)
    return None

def load_evaluation_data():
    """Load evaluation results"""
    eval_file = "results/ppo_missile_command/evaluations.npz"
    if os.path.exists(eval_file):
        data = np.load(eval_file)
        return {
            'timesteps': data['timesteps'],
            'results': data['results'],
            'ep_lengths': data['ep_lengths']
        }
    return None

def create_mean_reward_plot(progress_df, eval_data):
    """Create mean reward over training plot"""
    fig, ax = plt.subplots(figsize=(12, 8))

    if progress_df is not None and 'rollout/ep_rew_mean' in progress_df.columns:
        # Plot training rewards
        ax.plot(progress_df['time/total_timesteps'], progress_df['rollout/ep_rew_mean'],
                label='Training Mean Reward', linewidth=2, alpha=0.8)

    if eval_data is not None:
        # Plot evaluation rewards
        mean_rewards = np.mean(eval_data['results'], axis=1)
        std_rewards = np.std(eval_data['results'], axis=1)
        ax.plot(eval_data['timesteps'], mean_rewards, 'ro-', label='Evaluation Mean Reward',
                markersize=6, linewidth=2)
        ax.fill_between(eval_data['timesteps'], mean_rewards - std_rewards,
                       mean_rewards + std_rewards, alpha=0.3, color='red')

    ax.set_xlabel('Timesteps', fontsize=12)
    ax.set_ylabel('Mean Reward', fontsize=12)
    ax.set_title('Training Progress: Mean Reward Over Time', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/mean_reward.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_asset_survival_plot(progress_df):
    """Create asset survival analysis plot"""
    fig, ax = plt.subplots(figsize=(12, 8))

    if progress_df is not None:
        # Calculate survival metrics (inverse of destruction penalties)
        # In missile command, rewards are negative for destroyed assets
        if 'rollout/ep_rew_mean' in progress_df.columns:
            # Normalize survival rate (higher reward = better survival)
            rewards = progress_df['rollout/ep_rew_mean']
            max_reward = rewards.max()
            min_reward = rewards.min()
            survival_rate = (rewards - min_reward) / (max_reward - min_reward)

            ax.plot(progress_df['time/total_timesteps'], survival_rate * 100,
                    label='Asset Survival Rate (%)', linewidth=2, color='green')

    ax.set_xlabel('Timesteps', fontsize=12)
    ax.set_ylabel('Survival Rate (%)', fontsize=12)
    ax.set_title('Asset Survival Analysis', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig('results/asset_survival.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_interceptor_efficiency_plot(progress_df):
    """Create interceptor efficiency analysis"""
    fig, ax = plt.subplots(figsize=(12, 8))

    if progress_df is not None and len(progress_df) > 0:
        # Calculate efficiency metrics
        # Use entropy as proxy for exploration vs exploitation
        if 'train/entropy_loss' in progress_df.columns:
            entropy = -progress_df['train/entropy_loss']  # Make positive
            efficiency = (entropy - entropy.min()) / (entropy.max() - entropy.min()) * 100

            ax.plot(progress_df['time/total_timesteps'], efficiency,
                    label='Interceptor Efficiency (%)', linewidth=2, color='blue')

        # Add policy gradient loss for decision quality
        if 'train/policy_gradient_loss' in progress_df.columns:
            pg_loss = -progress_df['train/policy_gradient_loss']  # Make positive
            decision_quality = (pg_loss - pg_loss.min()) / (pg_loss.max() - pg_loss.min()) * 100

            ax.plot(progress_df['time/total_timesteps'], decision_quality,
                    label='Decision Quality (%)', linewidth=2, color='orange', alpha=0.7)

    ax.set_xlabel('Timesteps', fontsize=12)
    ax.set_ylabel('Efficiency (%)', fontsize=12)
    ax.set_title('Interceptor Efficiency Analysis', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig('results/interceptor_efficiency.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_stability_index_plot(progress_df):
    """Create training stability analysis"""
    fig, ax = plt.subplots(figsize=(12, 8))

    if progress_df is not None and len(progress_df) > 0:
        # Calculate stability metrics
        if 'train/value_loss' in progress_df.columns:
            # Value loss stability (lower is better)
            value_loss = progress_df['train/value_loss']
            stability = 100 - (value_loss - value_loss.min()) / (value_loss.max() - value_loss.min()) * 100

            ax.plot(progress_df['time/total_timesteps'], stability,
                    label='Value Function Stability (%)', linewidth=2, color='purple')

        if 'train/approx_kl' in progress_df.columns:
            # KL divergence (lower is more stable)
            kl_div = progress_df['train/approx_kl']
            kl_stability = 100 - (kl_div - kl_div.min()) / (kl_div.max() - kl_div.min()) * 100

            ax.plot(progress_df['time/total_timesteps'], kl_stability,
                    label='Policy Stability (KL-based) (%)', linewidth=2, color='red', alpha=0.7)

    ax.set_xlabel('Timesteps', fontsize=12)
    ax.set_ylabel('Stability Index (%)', fontsize=12)
    ax.set_title('Training Stability Analysis', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig('results/stability_index.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_training_summary_csv(progress_df, eval_data):
    """Create comprehensive training summary CSV"""
    summary_data = {}

    if progress_df is not None:
        summary_data.update({
            'total_timesteps': progress_df['time/total_timesteps'].max(),
            'final_mean_reward': progress_df['rollout/ep_rew_mean'].iloc[-1] if 'rollout/ep_rew_mean' in progress_df.columns else None,
            'final_mean_length': progress_df['rollout/ep_len_mean'].iloc[-1] if 'rollout/ep_len_mean' in progress_df.columns else None,
            'final_value_loss': progress_df['train/value_loss'].iloc[-1] if 'train/value_loss' in progress_df.columns else None,
            'final_policy_loss': progress_df['train/policy_gradient_loss'].iloc[-1] if 'train/policy_gradient_loss' in progress_df.columns else None,
            'final_entropy': -progress_df['train/entropy_loss'].iloc[-1] if 'train/entropy_loss' in progress_df.columns else None,
            'training_duration_minutes': progress_df['time/time_elapsed'].max() / 60 if 'time/time_elapsed' in progress_df.columns else None,
        })

    if eval_data is not None:
        summary_data.update({
            'best_eval_reward': np.max(np.mean(eval_data['results'], axis=1)),
            'final_eval_reward': np.mean(eval_data['results'][-1]),
            'eval_episodes': len(eval_data['results'][0]),
        })

    # Calculate improvement metrics
    if progress_df is not None and 'rollout/ep_rew_mean' in progress_df.columns:
        initial_reward = progress_df['rollout/ep_rew_mean'].iloc[0]
        final_reward = progress_df['rollout/ep_rew_mean'].iloc[-1]
        improvement = ((final_reward - initial_reward) / abs(initial_reward)) * 100 if initial_reward != 0 else 0
        summary_data['reward_improvement_percent'] = improvement

    # Create summary DataFrame
    summary_df = pd.DataFrame([summary_data])

    # Save to CSV
    summary_df.to_csv('results/training_progress_summary.csv', index=False)

    # Also save as JSON for easy reading
    with open('results/training_summary.json', 'w') as f:
        json.dump(summary_data, f, indent=2, default=str)

    return summary_df

def main():
    """Main analysis function"""
    print("Loading training data...")

    # Load data
    progress_df = load_progress_data()
    eval_data = load_evaluation_data()

    if progress_df is None:
        print("Warning: No progress.csv found. Some plots may be incomplete.")
    else:
        print(f"Loaded {len(progress_df)} training steps")

    if eval_data is None:
        print("Warning: No evaluations.npz found. Evaluation plots will be incomplete.")
    else:
        print(f"Loaded {len(eval_data['timesteps'])} evaluation points")

    # Create output directory
    os.makedirs('results', exist_ok=True)

    # Generate all plots
    print("Generating visualizations...")

    create_mean_reward_plot(progress_df, eval_data)
    print("✓ Created mean_reward.png")

    create_asset_survival_plot(progress_df)
    print("✓ Created asset_survival.png")

    create_interceptor_efficiency_plot(progress_df)
    print("✓ Created interceptor_efficiency.png")

    create_stability_index_plot(progress_df)
    print("✓ Created stability_index.png")

    # Generate summary CSV
    summary_df = create_training_summary_csv(progress_df, eval_data)
    print("✓ Created training_progress_summary.csv")
    print("✓ Created training_summary.json")

    print("\nAnalysis complete! Files saved in 'results/' directory:")
    print("- mean_reward.png")
    print("- asset_survival.png")
    print("- interceptor_efficiency.png")
    print("- stability_index.png")
    print("- training_progress_summary.csv")
    print("- training_summary.json")

    if summary_df is not None:
        print("\nTraining Summary:")
        for col in summary_df.columns:
            value = summary_df[col].iloc[0]
            if pd.notna(value):
                if isinstance(value, float):
                    print(".3f")
                else:
                    print(f"- {col}: {value}")

if __name__ == "__main__":
    main()
