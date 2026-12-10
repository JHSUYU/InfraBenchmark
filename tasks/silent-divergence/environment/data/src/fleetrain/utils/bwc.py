def bwc_tensor_model_parallel_rank(mpu=None):


    if mpu is None:

        return 0

    if hasattr(mpu, 'get_tensor_model_parallel_rank'):

        return mpu.get_tensor_model_parallel_rank()
    elif hasattr(mpu, 'get_slice_parallel_rank'):

        return mpu.get_slice_parallel_rank()
    else:

        return mpu.get_model_parallel_rank()


def bwc_tensor_model_parallel_world_size(mpu=None):


    if mpu is None:
        return 1

    if hasattr(mpu, 'get_tensor_model_parallel_world_size'):

        return mpu.get_tensor_model_parallel_world_size()
    elif hasattr(mpu, 'get_slice_parallel_world_size'):

        return mpu.get_slice_parallel_world_size()
    else:

        return mpu.get_model_parallel_world_size()


def bwc_tensor_model_parallel_group(mpu=None):


    if mpu is None:
        return None

    if hasattr(mpu, 'get_tensor_model_parallel_group'):

        return mpu.get_tensor_model_parallel_group()
    elif hasattr(mpu, 'get_slice_parallel_group'):

        return mpu.get_slice_parallel_group()
    else:

        return mpu.get_model_parallel_group()


def bwc_pipeline_parallel_world_size(mpu=None):

    world_size = 1
    if mpu is not None:
        if hasattr(mpu, 'get_pipeline_model_parallel_world_size'):

            world_size = mpu.get_pipeline_model_parallel_world_size()
        elif hasattr(mpu, 'get_pipe_parallel_world_size'):

            world_size = mpu.get_pipe_parallel_world_size()
    return world_size


def bwc_pipeline_parallel_group(mpu=None):

    if mpu is None:
        return None
    if hasattr(mpu, 'get_pipeline_model_parallel_group'):

        return mpu.get_pipeline_model_parallel_group()
    elif hasattr(mpu, 'get_pipe_parallel_group'):

        return mpu.get_pipe_parallel_group()
    assert False, 'mpu does not support pipeline parallel group'
