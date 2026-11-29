from dataclasses import dataclass
import numpy as np

from src.fitness import compute_fitness

PSO_VARIANCE = 0.15
PSO_MAX_VELOCITY = 0.3
PSO_INIT_VEL_RANGE = 0.5


@dataclass
class PSOConfig:
    """Konfiguracja parametrów algorytmu PSO."""

    num_particles: int = 30
    num_iterations: int = 25
    num_drones: int = 2
    w: float = 0.75
    c1: float = 2.73
    c2: float = 2.73
    variance: float = PSO_VARIANCE
    max_velocity: float = PSO_MAX_VELOCITY
    length: float = 0.35
    height: float = 0.15
    seed: int | None = None

@dataclass
class Particle:
    """Reprezentuje cząstkę roju przechowującą stany 3D wszystkich śledzonych dronów."""

    position: np.ndarray       
    velocity: np.ndarray       
    pbest: np.ndarray          
    pbest_value: float = -np.inf


class PSOOptimizer:
    """Algorytm PSO przewidujący pozycje 3D wielu dronów w klatce."""

    def __init__(
        self,
        num_particles: int = 30,
        num_iterations: int = 25,
        num_drones: int = 2,
        w: float = 0.75,
        c1: float = 2.73,
        c2: float = 2.73,
        variance: float = PSO_VARIANCE,
        max_velocity: float = PSO_MAX_VELOCITY,
        length: float = 0.35,
        height: float = 0.15,
        seed: int | None = None,
    ) -> None:
        self.num_particles = int(num_particles)
        self.num_iterations = int(num_iterations)
        self.num_drones = int(num_drones)
        self.w = float(w)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.variance = float(variance)
        self.max_velocity = float(max_velocity)
        self.length = float(length)
        self.height = float(height)
        self.rng = np.random.default_rng(seed)

        self.particles: list[Particle] = []
        self.gbest: np.ndarray = np.zeros((self.num_drones, 3), dtype=np.float32)
        self.gbest_value: float = -np.inf

    def _format_init_state(self, init_state: np.ndarray | list[np.ndarray]) -> np.ndarray:
        state = np.asarray(init_state, dtype=np.float32)
        if state.ndim == 1:
            if state.size != self.num_drones * 3:
                raise ValueError(
                    f"Oczekiwano wektora o długości {self.num_drones * 3}, otrzymano {state.size}."
                )
            return state.reshape(self.num_drones, 3)
        if state.shape != (self.num_drones, 3):
            raise ValueError(
                f"Oczekiwano tablicy o kształcie ({self.num_drones}, 3), otrzymano {state.shape}."
            )
        return state

    def _evaluate_fitness(
        self,
        positions: np.ndarray,
        masks_by_camera: dict,
        cameras: dict,
    ) -> float:
        """Ocenia pozycje 3D wszystkich dronów za pomocą funkcji compute_fitness."""
        pos_list = [positions[idx] for idx in range(self.num_drones)]
        return float(
            compute_fitness(
                positions=pos_list,
                masks_by_camera=masks_by_camera,
                cameras=cameras,
                length=self.length,
                height=self.height,
            )
        )

    def init(
        self,
        init_state: np.ndarray | list[np.ndarray],
        masks_by_camera: dict,
        cameras: dict,
    ) -> None:
        """Inicjalizuje cząstki wokół init_state oraz wyznacza początkowe pBest i gBest."""
        base_state = self._format_init_state(init_state)
        shape = (self.num_drones, 3)

        self.particles = []
        self.gbest = base_state.copy()
        self.gbest_value = -np.inf

        for idx in range(self.num_particles):
            noise = self.rng.normal(loc=0.0, scale=self.variance, size=shape).astype(
                np.float32
            )
            pos = base_state + noise
            vel = self.rng.uniform(
                low=-PSO_INIT_VEL_RANGE,
                high=PSO_INIT_VEL_RANGE,
                size=shape,
            ).astype(np.float32)

            fitness_val = self._evaluate_fitness(pos, masks_by_camera, cameras)
            particle = Particle(
                position=pos.copy(),
                velocity=vel,
                pbest=pos.copy(),
                pbest_value=fitness_val,
            )
            self.particles.append(particle)

            if idx == 0 or fitness_val > self.gbest_value:
                self.gbest_value = fitness_val
                self.gbest = pos.copy()

    def optimize(
        self,
        init_state: np.ndarray | list[np.ndarray],
        masks_by_camera: dict,
        cameras: dict,
    ) -> tuple[np.ndarray, float]:
        """Przeprowadza optymalizację PSO dla bieżącej klatki i zwraca (gbest, gbest_value)."""
        self.init(
            init_state=init_state,
            masks_by_camera=masks_by_camera,
            cameras=cameras,
        )
        shape = (self.num_drones, 3)

        for _ in range(self.num_iterations):
            for particle in self.particles:
                r1 = self.rng.random(size=shape, dtype=np.float32)
                r2 = self.rng.random(size=shape, dtype=np.float32)

                cognitive = self.c1 * r1 * (particle.pbest - particle.position)
                social = self.c2 * r2 * (self.gbest - particle.position)

                new_vel = self.w * particle.velocity + cognitive + social
                particle.velocity = np.clip(
                    new_vel, -self.max_velocity, self.max_velocity
                ).astype(np.float32)

                particle.position = (particle.position + particle.velocity).astype(
                    np.float32
                )

                fitness_val = self._evaluate_fitness(
                    particle.position, masks_by_camera, cameras
                )

                if fitness_val > particle.pbest_value:
                    particle.pbest_value = fitness_val
                    particle.pbest = particle.position.copy()

                if fitness_val > self.gbest_value:
                    self.gbest_value = fitness_val
                    self.gbest = particle.position.copy()

        return self.gbest.copy(), float(self.gbest_value)