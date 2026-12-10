




from .builder import CPUOpBuilder


class NotImplementedBuilder(CPUOpBuilder):
    BUILD_VAR = "FT_BUILD_NOT_IMPLEMENTED"
    NAME = "fleetrain_not_implemented"

    def __init__(self, name=None):
        name = self.NAME if name is None else name
        super().__init__(name=name)

    def absolute_name(self):
        return f'fleetrain.ops.comm.{self.NAME}_op'

    def load(self, verbose=True):
        raise ValueError("This op had not been implemented on CPU backend.")

    def sources(self):
        return []
