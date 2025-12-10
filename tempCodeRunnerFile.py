        for _ in range(self.n_substeps):
            p.stepSimulation()
            if self.use_gui: time.sleep(self.dt)
