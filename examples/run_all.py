#!/usr/bin/env python
"""Run every *.json in the current directory. Same as the `md-run` command.

Each JSON needs a top-level "job" field; md_sim/run_all.py lists the choices.

    cd my_job_folder
    python /path/to/run_all.py
"""

from md_sim.run_all import main

if __name__ == "__main__":
    main()
