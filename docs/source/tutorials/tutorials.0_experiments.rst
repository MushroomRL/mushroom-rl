How to make a simple experiment
===============================

The main purpose of MushroomRL is to simplify the scripting of RL experiments. A standard example of a script to run an
experiment in MushroomRL, consists of:

* an **initial part** where the setting of the experiment are specified;
* a **middle part** where the experiment is run;
* a **final part** where operations like evaluation, plot and save can be done.

A RL experiment consists of:

* an **environment**;
* an **agent**;
* a **core**.

An **environment** is the problem to be solved by the agent. It contains the function to move the agent in the
environment according to the provided action. The environment can be simply created with:

.. literalinclude:: code/simple_experiment.py
   :lines: 1-12

A MushroomRL **agent** is the algorithm that is run to learn in the environment. It consists of a policy approximator
and of the methods to improve the policy during the learning. It also contains the features to extract in the case of
environments with continuous state and action spaces. An agent can be defined this way:

.. literalinclude:: code/simple_experiment.py
   :lines: 14-29

This piece of code creates the policy followed by the agent (e.g. :math:`\varepsilon`-greedy) with
:math:`\varepsilon = 1`. Then, the policy approximator is created specifying the parameters to create it and the class
(in this case, scikit-learn's ``ExtraTreesRegressor``, used through our scikit-learn interface ``SklearnApproximator``).
Eventually, the agent is created calling the algorithm class and providing the approximator and the policy, together
with parameters used by the algorithm.

To run the experiment, the **core** module has to be used. This module requires the agent and the environment object
and contains the function to learn in the environment and evaluate the learned policy. It can be created with:

.. literalinclude:: code/simple_experiment.py
   :lines: 30

Once the core has been created, the agent can be trained collecting a dataset and fitting the policy:

.. literalinclude:: code/simple_experiment.py
   :lines: 32

In this case, the agent's policy is fitted only once, after that 1000 episodes have been collected. This is a common
practice in batch RL algorithms such as ``FQI`` where, initially, samples are randomly collected and then the policy is
fitted using the whole dataset of collected samples.

Eventually, some operations to evaluate the learned policy can be done. This way the user can, for instance, compute the
performance of the agent through the collected rewards during an evaluation run. Passing ``greedy=True`` to
:meth:`~mushroom_rl.core.Core.evaluate`, the agent acts greedily (using the greedy action of its policy, e.g. the argmax
of an :math:`\varepsilon`-greedy policy or the mean of a Gaussian one) starting from the provided initial states, then
the average cumulative discounted reward is returned. This works for step-based agents as well as for episodic
(black-box) ones, where the greedy evaluation uses the mean of the policy-parameter distribution.

.. literalinclude:: code/simple_experiment.py
   :lines: 34-
