# Human Locomotion using Reflex Control

Use conda env muscle.
buffer.py contains the delay buffers for skeleton state and muscle state
The controller pulls from the buffer with appropraite delay steps and outputs control stims. The env updates the states of both skeleton and muscle and then spits out sensor readings (muscle states and skeletons states, which are then pushed to the buffer). Reflex controller has to use the delayed feedback which can be called using buffer methods specific to leg and muscle. TODO - reflex controller


