




from .builder import NPUOpBuilder


class CPULionBuilder(NPUOpBuilder):
    BUILD_VAR = "FT_BUILD_CPU_LION"
    NAME = "cpu_lion"

    def __init__(self):
        super().__init__(name=self.NAME)

    def absolute_name(self):
        return f'fleetrain.ops.lion.{self.NAME}_op'

    def sources(self):
        return ['csrc/lion/cpu_lion.cpp', 'csrc/lion/cpu_lion_impl.cpp']

    def include_paths(self):
        args = super().include_paths()
        args += ['csrc/includes']
        return args
