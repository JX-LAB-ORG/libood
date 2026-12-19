#!/bin/bash
echo ">>> [inside shebang script] running unmodified OpenMP:"
./test_unmodified_omp
echo ">>> [inside shebang script] running Java MC Tick Sim:"
java tests/McTickSim.java
echo ">>> [inside shebang script] running Mesa Lavapipe Vulkan:"
./test_softgpu_vulkan
