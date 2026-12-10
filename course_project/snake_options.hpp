#pragma once

#include "snake_constants.hpp"

struct SnakeOptions
{
    double alpha = SnakeConstants::DEFAULT_ALPHA;
    double beta = SnakeConstants::DEFAULT_BETA;
    double gamma = SnakeConstants::DEFAULT_GAMMA;
    double balloonWeight = SnakeConstants::BALLOON_WEIGHT;
    int windowRadius = SnakeConstants::WINDOW_RADIUS;
    int resampleInterval = SnakeConstants::RESAMPLE_INTERVAL;
    float resampleSpacing = SnakeConstants::RESAMPLE_SPACING;
    float initialResampleSpacing = SnakeConstants::INITIAL_RESAMPLE_SPACING;
    float gaussianSigma = SnakeConstants::GAUSSIAN_SIGMA;
    int maxIterations = SnakeConstants::RUN_MAX_ITERATIONS;
    float convergenceMeanMovementThreshold =
        SnakeConstants::CONVERGENCE_MEAN_MOVEMENT_THRESHOLD;
    float convergenceMaxMovementThreshold =
        SnakeConstants::CONVERGENCE_MAX_MOVEMENT_THRESHOLD;
    int convergenceStableChecks = SnakeConstants::CONVERGENCE_STABLE_CHECKS;
};
