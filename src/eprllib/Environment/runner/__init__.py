"""
Helpers extracted from :class:`eprllib.Environment.EnvironmentRunner.EnvironmentRunner`.

Functions here never import the EnergyPlus API. They receive the ``exchange``
object (``api.exchange``) and the EnergyPlus ``state`` as arguments, so they
can be tested with mocks.
"""
