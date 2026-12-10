




from .builder import NPUOpBuilder


class NotImplementedBuilder(NPUOpBuilder):
    BUILD_VAR = "FT_BUILD_NOT_IMPLEMENTED"
    NAME = "fleetrain_not_implemented"

    def __init__(self, name=None):
        name = self.NAME if name is None else name
        super().__init__(name=name)

    def absolute_name(self):
        return f'fleetrain.ops.comm.{self.NAME}_op'

    def load(self, verbose=True):
        raise ValueError("This op had not been implemented on NPU backend.")

    def sources(self):
        return []

    def cxx_args(self):
        return []

    def extra_ldflags(self):
        return []

    def include_paths(self):
        return []
