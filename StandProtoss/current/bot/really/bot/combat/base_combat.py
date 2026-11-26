from typing import TYPE_CHECKING, Protocol, Union

from ares.managers.manager_mediator import ManagerMediator
from sc2.unit import Unit
from sc2.units import Units

if TYPE_CHECKING:
    from ares import AresBot


class BaseCombat(Protocol):
    """Basic interface that all combat classes should follow.

    Parameters
    ----------
    ai : AresBot
        Bot object that will be running the game
    config : Dict[Any, Any]
        Dictionary with the data from the configuration file
    mediator : ManagerMediator         u
        Used for getting information from managers in Ares.
    """

    ai: "AresBot"
    config: dict
    mediator: ManagerMediator

    def execute(self, units: Union[list[Unit], Units], **kwargs) -> None:
        """Execute the implemented behavior.

        This should be called every step.

        Parameters
        ----------
        units : list[Unit]
            The exact units that will be controlled by
            the implemented `BaseUnit` class.
        **kwargs :
            See combat subclasses docstrings for supported kwargs.

        """
        ...
        
    def iwsp_should_engage(
        self,
        squad_units: Units | list[Unit],
        nearby_enemies: Units | list[Unit],
        currently_engaging: bool = False,
    ) -> bool:
        """Uses `self.ai.iwsp` with domain-matched DPS, supply, and hysteresis."""
        from bot.iwsp_helpers import iwsp_should_engage

        return iwsp_should_engage(
            self.ai, squad_units, nearby_enemies, currently_engaging=currently_engaging
        )

    def iwsp_pick_target(
        self, attacker: Unit, targets: Units | list[Unit]
    ) -> Unit | None:
        """Ranks enemy targets using `self.ai.iwsp`."""
        from bot.iwsp_helpers import iwsp_pick_target

        return iwsp_pick_target(self.ai, attacker, targets)

    def iwsp_shoot_in_range(
        self, unit: Unit, targets: Units | list[Unit], extra_range: float = 0.0
    ):
        """Returns an AttackTarget behavior for the best iWSP-scored target in range."""
        from bot.iwsp_helpers import iwsp_shoot_in_range

        return iwsp_shoot_in_range(self.ai, unit, targets, extra_range=extra_range)

    def iwsp_retreat_hp_threshold(
        self,
        unit: Unit,
        nearby_enemies: Units | list[Unit],
        has_heal_or_shield: bool = False,
        is_air_harasser: bool = False,
    ) -> float:
        """Returns dynamic retreat HP/shield threshold from `self.ai.iwsp`."""
        from bot.iwsp_helpers import iwsp_retreat_hp_threshold

        return iwsp_retreat_hp_threshold(
            self.ai,
            unit,
            nearby_enemies,
            has_heal_or_shield=has_heal_or_shield,
            is_air_harasser=is_air_harasser,
        )
