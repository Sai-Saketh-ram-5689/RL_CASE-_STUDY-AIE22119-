from gym_missile_command.environment.missile_command import MissileCommandEnv

# create environment
env = MissileCommandEnv()

# reset
obs, info = env.reset()
print("Obs shape:", obs.shape)

# step a few times
for _ in range(5):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print("Action:", action, "Reward:", reward, "Terminated:", terminated)
    env.render(mode="processed_observation")  # shows pygame window

env.close()
