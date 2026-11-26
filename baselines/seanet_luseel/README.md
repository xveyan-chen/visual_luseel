# Stereo-independent SEANet baseline

This adapter keeps the official SEANet architecture unchanged while applying it
independently to the left and right mixture channels with shared parameters.
It uses only frozen 512-D target lip features. It never reads DoA labels,
GCC-PHAT, IPD/ILD, or target identity frames.

Checkpoints are selected by validation SI-SNRi. Evaluation must use the same
locked hard2/hard3 test protocol as Visual LuSeeL.
