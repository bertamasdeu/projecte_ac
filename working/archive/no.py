import numpy as np
d = np.load("uci_windows_128.npz")
d["X"]        # les finestres
d["y"]        # les activitats
d["subject"]  # les persones
