# created by Dr. Lalatendu Behera
"""mcsched: schedulability analysis and simulation for dual-criticality
implicit-deadline sporadic task systems.

This package accompanies the paper "EVD: An Efficient Virtual Deadline
Algorithm for Mixed-criticality Systems". It provides

* the task model of Section 3 of the paper            (:mod:`mcsched.model`)
* the random task-set generator of Section 8.1        (:mod:`mcsched.generator`)
* the offline admission tests of EVD and of the
  compared algorithms EDF-VD, MC-Flex, EDF-AD          (:mod:`mcsched.analysis`)
* a discrete-event runtime simulator (rules R1--R4)    (:mod:`mcsched.sim`)
* the experiments E1--E12 of Section 8                (:mod:`mcsched.experiments`)
"""

__version__ = "1.0.0"
