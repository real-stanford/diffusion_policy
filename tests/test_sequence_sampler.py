import numpy as np

from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler


def test_selected_episodes_shorter_than_the_horizon():
    buffer = ReplayBuffer.create_empty_numpy()
    buffer.add_episode({'obs': np.array([[1], [2]])})
    buffer.add_episode({'obs': np.array([[3], [4], [5]])})
    mask = np.array([True, False])

    sampler = SequenceSampler(buffer, sequence_length=3, episode_mask=mask)
    assert len(sampler) == 0
    assert sampler.indices.shape == (0, 4)
    assert sampler.indices.dtype == np.int64

    padded = SequenceSampler(buffer, sequence_length=3, episode_mask=mask, pad_after=1)
    assert len(padded) == 1
    np.testing.assert_array_equal(padded.sample_sequence(0)['obs'], [[1], [2], [2]])

    full = SequenceSampler(buffer, sequence_length=3)
    assert len(full) == 1
    np.testing.assert_array_equal(full.sample_sequence(0)['obs'], [[3], [4], [5]])
