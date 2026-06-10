"""Manual Flappy Bird player.

Press SPACE to flap. Close the game window to quit.
"""

import flappy_bird_gymnasium  # noqa: F401 - registers the environment
import gymnasium as gym
import pygame


def main():
    env = gym.make("FlappyBird-v0", render_mode="human")
    _state, _info = env.reset()
    done = False

    while not done:
        action = 0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                action = 1

        if not done:
            _state, _reward, terminated, truncated, _info = env.step(action)
            done = terminated or truncated
            env.render()

    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
