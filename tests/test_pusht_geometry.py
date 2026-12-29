import numpy as np

from diffusion_policy.env.pusht.pusht_env import PushTEnv, pymunk_to_shapely


def test_pusht_reward_geometry():
    env = PushTEnv(reset_to_state=[50, 50, 256, 256, 0])
    try:
        env.reset()
        block = pymunk_to_shapely(env.block, env.block.shapes)
        assert block.is_valid
        assert np.isclose(block.area, 120 * 30 + 90 * 30)

        # The upright T partially overlaps the rotated goal.
        _, reward, done, _ = env.step(None)
        assert 0 < reward < 1
        assert not done

        env.block.angle = env.goal_pose[2]
        env.block.position = env.goal_pose[:2].tolist()
        rotated = pymunk_to_shapely(env.block, env.block.shapes)
        assert rotated.is_valid
        assert rotated.geom_type == 'Polygon'
        _, reward, done, _ = env.step(None)
        assert reward == 1
        assert done
    finally:
        env.close()
