




from .builder import SYCLOpBuilder


class CPUAdagradBuilder(SYCLOpBuilder):
    BUILD_VAR = "FT_BUILD_CPU_ADAGRAD"
    NAME = "cpu_adagrad"

    def __init__(self):
        super().__init__(name=self.NAME)

    def absolute_name(self):
        return f'fleetrain.ops.adagrad.{self.NAME}_op'

    def sources(self):
        return ['csrc/xpu/adagrad/cpu_adagrad.cpp', 'csrc/xpu/common/custom_cuda_kernel.dp.cpp']

    def include_paths(self):
        return ['csrc/xpu/includes']
