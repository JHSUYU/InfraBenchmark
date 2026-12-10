




from fleetrain.utils.torch import required_torch_version


def is_torch_elastic_compatible():
    '''
        Helper to lookup torch version. Elastic training is
        introduced in 1.11.x
    '''
    return required_torch_version(min_version=1.11)
