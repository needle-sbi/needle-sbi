Python Interface
================

``needle.api`` is the interface for use outside a running orchestrator. Its members are re-exported
from the top-level package and imported lazily, so ``import needle`` stays fast and every object
below is available as ``needle.<name>``.

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - Purpose
     - Object
     - Module
   * - Set up a project
     - ``init``, ``InitResult``, ``configure_law``, ``configure_b2luigi``
     - :doc:`needle.api.init <init>`, :doc:`needle.api.law_settings <law_settings>`
   * - Configure
     - ``load_config``
     - :doc:`needle.api.config <config>`
   * - Train
     - ``run``, ``RunResult``, ``train_single``
     - :doc:`needle.api.run <run>`, :doc:`needle.api.train <train>`
   * - Read a finished run
     - ``read_dag``, ``DAG``, ``load_snapshot``
     - :doc:`needle.api.graph <graph>`
   * - Infer
     - ``load``, ``PseudoModel``
     - :doc:`needle.api.pseudo_model <pseudo_model>`
   * - Infer (reference implementation)
     - ``Estimator``
     - :doc:`needle.api.eval <eval>`
   * - Aggregate
     - ``aggregate_siblings``, ``Aggregator``
     - :doc:`needle.api.aggregation <aggregation>`
   * - Likelihood ratio
     - ``density_ratio``, ``log_density_ratio``
     - :doc:`needle.api.ratio <ratio>`

A complete session uses one object from each of three rows:

.. code-block:: python

   import needle

   needle.run("MainTask", config_file="conf/config.yaml", results_path="runs/my_run")
   model = needle.load("runs/my_run")
   y = model(x)

See :doc:`/concepts/pseudo_model` for how the last two lines work.

.. toctree::
   :maxdepth: 2

   config
   init
   law_settings
   run
   train
   graph
   pseudo_model
   eval
   aggregation
   ratio
