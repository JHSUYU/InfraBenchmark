




from .builder import NPUOpBuilder


class CPUAdagradBuilder(NPUOpBuilder):
    BUILD_VAR = "FT_BUILD_CPU_ADAGRAD"
    NAME = "cpu_adagrad"

    def __init__(self):
        super().__init__(name=self.NAME)

    def absolute_name(self):
        return f'fleetrain.ops.adagrad.{self.NAME}_op'

    def sources(self):
        return ['csrc/adagrad/cpu_adagrad.cpp']

    def include_paths(self):
        args = super().include_paths()
        args += ['csrc/includes']
        return args
