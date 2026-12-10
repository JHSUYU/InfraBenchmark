class Backend(object):

    def __init__(self, name='backend', rank=0, size=1):
        self.name = name

        self.world_group = None
        self.world_size = size
        self.world_rank = rank

        self.process_groups = []
        self.initialized = False

    def is_initialized(self):
        return self.initialized

    def new_group(self):

        pass

    def init_process_group(self):


        self.initialized = True
