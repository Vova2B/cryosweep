"""Synthetic Hall field loops at twelve held temperatures (300 K down to 80 K in 20 K steps):
more temperatures than the default ten-colour cycle, so two temperatures share a categorical
colour until the figure colours its family by T. Built with make_hall_cooling_loops' writer
(seeded); regenerate with `python make_hall_many_t.py`."""
from make_hall_cooling_loops import write_hall_cooling_loops

TEMPS = tuple(300.0 - 20.0 * i for i in range(12))

if __name__ == "__main__":
    import pathlib
    print(write_hall_cooling_loops(pathlib.Path(__file__).parent / "hall_many_t_synth.dat",
                                   temps=TEMPS, seed=3))
