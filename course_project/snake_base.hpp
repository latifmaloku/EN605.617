#pragma once

#include "snake_constants.hpp"
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

/**
 * @class Snake_Base
 * @brief Base class shared by Snake implementations.
 *
 * Stores the source image, active contour points, energy weights, and
 * configurable contour evolution parameters. It also provides shared
 * initialization, validation, resampling, visualization, and point access.
 */
class Snake_Base
{
public:
    /**
     * @brief Constructs a Snake with configurable contour parameters.
     *
     * @param alpha Elasticity weight
     * @param beta Rigidity weight
     * @param gamma External image energy weight
     * @param balloonWeight Balloon force weight
     * @param windowRadius Local candidate search radius
     * @param resampleInterval Iterations between contour resampling
     * @param resampleSpacing Distance between points during resampling
     * @param initialResampleSpacing Distance between initial contour points
     * @param gaussianSigma Standard deviation of the Gaussian smoothing kernel
     */
    Snake_Base(double alpha = SnakeConstants::DEFAULT_ALPHA,
               double beta = SnakeConstants::DEFAULT_BETA,
               double gamma = SnakeConstants::DEFAULT_GAMMA,
               double balloonWeight = SnakeConstants::BALLOON_WEIGHT,
               int windowRadius = SnakeConstants::WINDOW_RADIUS,
               int resampleInterval = SnakeConstants::RESAMPLE_INTERVAL,
               float resampleSpacing = SnakeConstants::RESAMPLE_SPACING,
               float initialResampleSpacing = SnakeConstants::INITIAL_RESAMPLE_SPACING,
               float gaussianSigma = SnakeConstants::GAUSSIAN_SIGMA)
        : m_alpha(alpha),
          m_beta(beta),
          m_gamma(gamma),
          m_balloonWeight(balloonWeight),
          m_windowRadius(std::clamp(windowRadius,
                                    SnakeConstants::WINDOW_RADIUS_MIN,
                                    SnakeConstants::WINDOW_RADIUS_MAX)),
          m_resampleInterval(resampleInterval > 0 ? resampleInterval : 1),
          m_resampleSpacing(resampleSpacing > 0.0f ? resampleSpacing : 0.1f),
          m_initialResampleSpacing(initialResampleSpacing > 0.0f
                                        ? initialResampleSpacing
                                        : 0.1f),
          m_gaussianSigma(gaussianSigma > 0.0f ? gaussianSigma : 0.1f)
    {
    }

    virtual ~Snake_Base() = default;

    /**
     * @brief Initializes the active contour with an image and starting points.
     *
     * @param[in] image Source image
     * @param[in] initialPoints Ordered initial contour points
     */
    virtual void initialize(const cv::Mat &image,
                            const std::vector<cv::Point> &initialPoints)
    {
        m_progressWindowCreated = false;
        m_progressWindowWasVisible = false;
        m_progressWindowClosed = false;
        // Store a copy of the image and resample the initial contour points
        m_image = image.clone();
        m_snakePoints = convertToIntegerPoints(resampleClosedContour(
            convertToFloatPoints(initialPoints), m_initialResampleSpacing));

        std::cout << "Snake initialized with " << m_snakePoints.size()
                  << " evenly spaced points.\n";
    }

    /**
     * @brief Executes the contour evolution.
     *
     * @param maxIterations Maximum number of optimization iterations
     * @param meanMovementThreshold Maximum mean rounded-pixel movement
     * @param maxMovementThreshold Maximum rounded-pixel movement of any point
     * @param stableChecksRequired Consecutive stable iterations required
     */
    virtual void run(
        int maxIterations = SnakeConstants::DEFAULT_MAX_ITERATIONS,
        float meanMovementThreshold =
            SnakeConstants::CONVERGENCE_MEAN_MOVEMENT_THRESHOLD,
        float maxMovementThreshold =
            SnakeConstants::CONVERGENCE_MAX_MOVEMENT_THRESHOLD,
        int stableChecksRequired =
            SnakeConstants::CONVERGENCE_STABLE_CHECKS) = 0;

    /**
     * @brief Retrieves the current contour points.
     *
     * @return contour points as vector
     */
    std::vector<cv::Point> getPoints() const
    {
        return m_snakePoints;
    }

    /**
     * @brief Retrieves the most recent contour-update wall time, excluding visualization.
     * @return Contour-update time in milliseconds
     */
    double getLastContourUpdateTimeMilliseconds() const
    {
        return m_lastContourUpdateTimeMilliseconds;
    }

    bool wasProgressWindowClosed() const
    {
        static const std::string windowName = "Active Contour Evolution";
        if (!m_progressWindowClosed && m_progressWindowWasVisible &&
            cv::getWindowProperty(windowName, cv::WND_PROP_VISIBLE) <= 0.0)
        {
            m_progressWindowClosed = true;
        }
        return m_progressWindowClosed;
    }

    // Prints the shared timing, resampling, convergence, and completion results.
    static void printRunSummary(const char *implementation,
                                int resamplingCount,
                                size_t finalPointCount,
                                double setupTime,
                                double contourUpdateTime,
                                double visualizationTime,
                                double contourUpdateWallTime,
                                int convergenceIteration,
                                int maxIterations)
    {
        std::cout << implementation << " periodic resampling operations: "
                  << resamplingCount << '\n'
                  << implementation << " final contour points: "
                  << finalPointCount << '\n';
        std::cout << implementation << " setup time: " << setupTime << " ms\n";
        std::cout << implementation << " contour update time: "
                  << contourUpdateTime << " ms\n";
        std::cout << implementation << " visualization time: "
                  << visualizationTime << " ms\n";
        std::cout << implementation << " active time: "
                  << setupTime + contourUpdateWallTime << " ms\n";
        if (convergenceIteration > 0)
        {
            std::cout << implementation << " converged at iteration: "
                      << convergenceIteration << '\n';
        }
        else
        {
            std::cout << implementation << " did not converge within "
                      << maxIterations << " iterations.\n";
        }
        std::cout << "Finished Active Contour.\n";
    }

protected:
    /**
     * @brief Converts an image to 8-bit grayscale.
     *
     * @param image Input image
     * @return Grayscale image
     */
    static cv::Mat convertToGray8(const cv::Mat &image)
    {
        if (image.empty())
        {
            throw std::runtime_error("Input image must be non-empty.");
        }

        cv::Mat gray;
        if (image.channels() == 3)
            cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        else if (image.channels() == 4)
            cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
        else if (image.channels() == 1)
            gray = image;
        else
            throw std::runtime_error(
                "Input image must have 1, 3, or 4 channels.");

        if (gray.depth() != CV_8U)
            gray.convertTo(gray, CV_8U);
        if (!gray.isContinuous())
            gray = gray.clone();
        return gray;
    }
    /**
     * @brief Builds a Gaussian kernel for smoothing.
     * @param sigma Standard deviation of the Gaussian distribution.
     * @param weights Array to store the computed Gaussian weights.
     */
    static void buildGaussianKernel(float sigma, float *weights)
    {
        float sum = 0.0f;
        // Compute the Gaussian weights for the kernel
        for (int i = -SnakeConstants::GAUSSIAN_RADIUS;
             i <= SnakeConstants::GAUSSIAN_RADIUS; ++i)
        {
            const float value =
                std::exp(-(static_cast<float>(i * i)) /
                         (2.0f * sigma * sigma));
            weights[i + SnakeConstants::GAUSSIAN_RADIUS] = value;
            sum += value;
        }
        for (int i = 0; i < SnakeConstants::GAUSSIAN_SIZE; ++i)
            weights[i] /= sum;
    }
    /**
     * @brief Converts a vector of integer points to a vector of float points.
     * @param points Vector of integer points to convert.
     * @return Vector of float points.
     */
    static std::vector<cv::Point2f> convertToFloatPoints(
        const std::vector<cv::Point> &points)
    {
        std::vector<cv::Point2f> converted;
        converted.reserve(points.size());
        for (const cv::Point &point : points)
            converted.emplace_back(static_cast<float>(point.x),
                                   static_cast<float>(point.y));
        return converted;
    }

    /**
     * @brief Converts a vector of float points to a vector of integer points.
     * @param points Vector of float points to convert.
     * @return Vector of integer points.
     */
    static std::vector<cv::Point> convertToIntegerPoints(
        const std::vector<cv::Point2f> &points)
    {
        std::vector<cv::Point> converted;
        converted.reserve(points.size());
        for (const cv::Point2f &point : points)
            converted.emplace_back(cvRound(point.x), cvRound(point.y));
        return converted;
    }

    /**
     * @brief Checks whether the Snake is ready to run.
     *
     * @param maxIterations Maximum number of optimization iterations
     * @param implementationName Name used in validation error messages
     * @return true if initialization and iteration settings are valid
     */
    bool canRun(int maxIterations, const char *implementationName,
                float meanMovementThreshold, float maxMovementThreshold,
                int stableChecksRequired) const
    {
        // Validate that the image and contour points are properly initialized
        if (m_image.empty() ||
            m_snakePoints.size() < SnakeConstants::MIN_CONTOUR_POINTS)
        {
            std::cerr << "Error: " << implementationName
                      << " must be initialized with a valid image and >= 3 points.\n";
            return false;
        }
        // Validate that the image dimensions are within acceptable limits
        if (m_image.cols < 3 || m_image.rows < 3)
        {
            std::cerr << "Error: Image must be at least 3x3 pixels.\n";
            return false;
        }
        // Validate that the image dimensions do not exceed the maximum pixel index range
        if (m_image.cols >
            std::numeric_limits<int>::max() / m_image.rows)
        {
            std::cerr << "Error: Image dimensions exceed the supported pixel index range.\n";
            return false;
        }
        // Validate that the iteration and convergence parameters are positive and finite
        if (maxIterations <= 0 ||
            !std::isfinite(meanMovementThreshold) ||
            meanMovementThreshold < 0.0f ||
            !std::isfinite(maxMovementThreshold) ||
            maxMovementThreshold < 0.0f ||
            stableChecksRequired <= 0)
        {
            std::cerr << "Error: " << implementationName
                      << " requires positive iterations and stable checks, "
                         "and finite nonnegative movement thresholds.\n";
            return false;
        }
        return true;
    }

    /**
     * @brief Draws the current contour and iteration number on the source image.
     *
     * @param[in] points Current contour points
     * @param iter Current iteration number
     * @return True while the progress window remains open.
     */
    bool visualizeProgress(const std::vector<cv::Point> &points, int iter) const
    {
        static const std::string windowName = "Active Contour Evolution";
        if (m_progressWindowClosed)
            return false;
        if (m_progressWindowCreated)
        {
            const double windowVisibility =
                cv::getWindowProperty(windowName, cv::WND_PROP_VISIBLE);
            if (m_progressWindowWasVisible && windowVisibility <= 0.0)
            {
                m_progressWindowClosed = true;
                return false;
            }
        }
        else
        {
            cv::namedWindow(windowName, cv::WINDOW_AUTOSIZE);
            m_progressWindowCreated = true;
        }

        // Create a copy of the original image to draw on
        cv::Mat display = m_image.clone();
        if (points.size() > 1)
        {
            // Draw lines between consecutive points and connect the last to the first
            for (size_t i = 0; i < points.size(); ++i)
            {
                cv::line(display, points[i], points[(i + 1) % points.size()],
                         cv::Scalar(0, 255, 0), 2);
                cv::circle(display, points[i], 2,
                           cv::Scalar(0, 0, 255), -1);
            }
        }
        cv::putText(display, "Iteration: " + std::to_string(iter),
                    cv::Point(15, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                    cv::Scalar(255, 255, 0), 2);
        cv::putText(display, "Press Esc to exit", cv::Point(15, 58),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 255), 2);
        cv::imshow(windowName, display);
        const int key = cv::waitKey(1);
        if (key == 27)
        {
            m_progressWindowClosed = true;
            return false;
        }
        const double windowVisibility =
            cv::getWindowProperty(windowName, cv::WND_PROP_VISIBLE);
        m_progressWindowWasVisible =
            m_progressWindowWasVisible || windowVisibility > 0.0;
        if (m_progressWindowWasVisible && windowVisibility <= 0.0)
        {
            m_progressWindowClosed = true;
            return false;
        }
        return true;
    }

    /**
     * @brief Draws floating-point contour points after converting them to pixels.
     *
     * @param[in] points Current floating-point contour points
     * @param iter Current iteration number
     * @return True while the progress window remains open.
     */
    bool visualizeProgress(const std::vector<cv::Point2f> &points, int iter) const
    {
        return visualizeProgress(convertToIntegerPoints(points), iter);
    }


    /**
     * @brief Resamples a closed contour of floating-point points at equal spacing.
     *
     * @param[in] rawPoints Original ordered contour points
     * @param spacing Requested distance between output points
     * @return Resampled floating-point contour points
     */
    static std::vector<cv::Point2f> resampleClosedContour(
        const std::vector<cv::Point2f> &rawPoints, float spacing)
    {
        std::vector<cv::Point2f> clean;
        clean.reserve(rawPoints.size());
        // Remove duplicate points that are too close together
        for (const cv::Point2f &point : rawPoints)
        {
            if (clean.empty() ||
                cv::norm(point - clean.back()) > SnakeConstants::GEOMETRY_EPSILON)
            {
                clean.push_back(point);
        }
        }

        if (clean.size() > 1 &&
            cv::norm(clean.front() - clean.back()) <= SnakeConstants::GEOMETRY_EPSILON)
        {
            clean.pop_back();
        }
        if (clean.size() < SnakeConstants::MIN_CONTOUR_POINTS)
        {
            return clean;
        }
        // Compute the lengths of each segment and the total perimeter
        std::vector<float> lengths(clean.size());
        float perimeter = 0.0f;
        for (size_t i = 0; i < clean.size(); ++i)
        {
            lengths[i] = cv::norm(clean[(i + 1) % clean.size()] - clean[i]);
            perimeter += lengths[i];
        }
        if (perimeter <= SnakeConstants::GEOMETRY_EPSILON)
        {
            return clean;
        }

        const int outputCount = std::max(
            3, static_cast<int>(std::round(perimeter / spacing)));
        std::vector<cv::Point2f> output;
        output.reserve(outputCount);

        size_t segment = 0;
        float segmentStart = 0.0f;
        // Generate evenly spaced points along the contour
        for (int i = 0; i < outputCount; ++i)
        {
            const float target = perimeter * static_cast<float>(i) / outputCount;
            while (segment + 1 < clean.size() &&
                   segmentStart + lengths[segment] < target)
            {
                segmentStart += lengths[segment];
                ++segment;
            }
            // Interpolate between the two points of the current segment
            const float segmentLength = lengths[segment];
            const float t = (segmentLength > SnakeConstants::ENERGY_EPSILON)
                                ? (target - segmentStart) / segmentLength
                                : 0.0f;
            const cv::Point2f &a = clean[segment];
            const cv::Point2f &b = clean[(segment + 1) % clean.size()];
            output.emplace_back(
                a.x + t * (b.x - a.x),
                a.y + t * (b.y - a.y));
        }
        return output;
    }
    // Member variables for contour evolution parameters and state
    double m_alpha;
    double m_beta;
    double m_gamma;
    double m_balloonWeight;
    int m_windowRadius;
    int m_resampleInterval;
    float m_resampleSpacing;
    float m_initialResampleSpacing;
    float m_gaussianSigma;
    double m_lastContourUpdateTimeMilliseconds = 0.0;
    cv::Mat m_image;
    std::vector<cv::Point> m_snakePoints;
    mutable bool m_progressWindowCreated = false;
    mutable bool m_progressWindowWasVisible = false;
    mutable bool m_progressWindowClosed = false;
};
