import torch


def pytest_sessionstart(session):
    # Small CPU fixtures are substantially faster without a large thread pool.
    torch.set_num_threads(2)
