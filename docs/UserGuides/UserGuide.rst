User Guide
==========

The following guides will help you understand how to use the different components 
of the eprllib library, including how to define and use reward functions, filters, 
action mappers, connectors, and episodes.

.. toctree::
   :maxdepth: 1
   :caption: User Guides:

   ActionMappers API
   Filters API
   Connectors API
   Rewards API
   Episodes API

Occupancy forecasts
-------------------

Set ``user_occupation_forecast=True`` in an agent's ``ObservationSpec`` and
provide an ``occupation_schedule`` actuator. The default forecast uses
``calculate_occupancy_forecast`` and the observation's ``user_type``,
``zone_type``, ``confidence_level`` and ``lambdaa``. The default user profile
is the first entry in ``eprllib.Utils.constants.OCCUPATION_PROFILES``; select
another using ``user_type``. Occupancy actuation still uses the existing
``calculate_occupancy`` function.

Forecasts contain a rolling 24 hours (potentially spanning today and tomorrow),
not 48 hours. Each hour has one probability per EnergyPlus zone timestep. Set
``occupation_forecast_timesteps_per_hour`` in the observation spec to match the
model's timesteps per hour (1 to 6, default 6); it determines the observation
space size. The bundled profiles contain six values per hour and are also used
for occupancy actuation. The existing
``occupation_prediction_hours`` argument is passed to the function for
compatibility but does not change this 24-hour observation contract.

To replace the forecast for all agents, supply a module-level callable via
``EnvironmentConfig.generals`` or the ``occupancy_forecast_fn`` key in an
environment configuration dictionary:

.. code:: python

    from eprllib import EnvironmentConfig, ObservationSpec

    def my_forecast(current_hour, current_day, current_month, current_year,
                    user_type, zone_type, occupation_prediction_hours,
                    confidence_level, lambdaa, num_time_steps_in_hour):
        return {
            hour: {step: 0.5 for step in range(1, num_time_steps_in_hour + 1)}
            for hour in range(24)
        }

    config = EnvironmentConfig()
    config.generals(occupancy_forecast_fn=my_forecast)
    observation = ObservationSpec(
        variables=[("Zone Mean Air Temperature", "ZONE ONE")],
        user_occupation_forecast=True,
        occupation_schedule=("Schedule:Constant", "Schedule Value", "OCCUPANCY"),
        occupation_forecast_timesteps_per_hour=6,
        user_type="Office schedule 1",
    )

The callable must accept the ten positional arguments shown above and return a
mapping with exactly the hour keys 0 through 23. Each hour must map the
one-based timestep keys to finite numeric probabilities between 0 and 1.
The runner validates the callable and its result before using the forecast.
