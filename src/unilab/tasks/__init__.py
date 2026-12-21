"""Production task registry bootstrap.

Concrete task implementations live in this package.  The registry imports the
explicit leaf-module list directly, so registration stays deterministic and
does not depend on package discovery or import order.
"""

__unilab_registry_modules__ = (
    "unilab.tasks.locomotion.go2",
    "unilab.tasks.locomotion.g1",
    "unilab.tasks.locomotion.cyberduck",
    "unilab.tasks.motion_tracking.g1",
    "unilab.tasks.supermimic.registry",
    "unilab.tasks.UFO.registry",
)

__all__ = ["__unilab_registry_modules__"]
