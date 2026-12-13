# Real-Time Hand Gesture Robot Navigation Demo

## Overview

This demo uses MediaPipe and a trained MLP classifier to control a virtual robot through real-time hand gestures. The objective is to navigate through the map, collect coins, avoid obstacles, and reach the destination.

## Installation

From the project root, install the required dependencies:

```bash
pip install -r requirements.txt
pip install pygame
```

## Run the Demo

```bash
python robot_nav/run_demo.py
```

Allow camera access when prompted.

## Gesture Controls

| Gesture | Robot Action |
|---|---|
| Open palm | Stop |
| Index finger pointing up | Move forward |
| Closed fist | Move backward |
| Two fingers pointing left | Turn left |
| Two fingers pointing right | Turn right |
| Thumbs up | Increase speed |
| Thumbs down | Decrease speed |
| No hand or invalid gesture | Stop |

## Keyboard Controls

- R: Reset the navigation task
- ESC: Exit the application

## Safety Mechanisms

- Confidence threshold of 0.83
- Three consecutive frames required for command confirmation
- Immediate STOP execution after passing the confidence threshold
- Automatic stopping when no hand is detected

## Features

- Real-time hand landmark and skeleton visualization
- Gesture prediction and confidence display
- Interactive navigation and collision detection
- Adjustable speed levels
- Coin collection and scoring
- Real-time trajectory visualization

## Model

The demo uses the trained MLP model from `models_landmark/mlp_model.pt`.
No additional training is required.