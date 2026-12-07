#include "contour_selector.hpp"
#include "snake_CPU.hpp"
#ifndef NO_GPU
#include "snake_GPU.hpp"
#endif
#include "snake_constants.hpp"
#include "snake_options.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <cstdlib>

namespace
{
    // Helper function to parse a double option from command line arguments
    bool parseOptionDouble(int argc, char **argv, int &i,
                           const char *name, double &value)
    {
        if (i + 1 >= argc)
        {
            std::cerr << "Error: " << name << " requires a value.\n";
            return false;
        }
        char *end = nullptr;
        value = std::strtod(argv[++i], &end);
        if (end == argv[i] || *end != '\0')
        {
            std::cerr << "Error: Invalid value for " << name << ".\n";
            return false;
        }
        return true;
    }
    // Helper function to parse an integer option from command line arguments
    bool parseOptionInt(int argc, char **argv, int &i,
                        const char *name, int &value)
    {
        if (i + 1 >= argc)
        {
            std::cerr << "Error: " << name << " requires a value.\n";
            return false;
        }
        char *end = nullptr;
        long parsed = std::strtol(argv[++i], &end, 10);
        if (end == argv[i] || *end != '\0')
        {
            std::cerr << "Error: Invalid value for " << name << ".\n";
            return false;
        }
        value = static_cast<int>(parsed);
        return true;
    }

#ifndef NO_GPU
    struct FFTPreviewActions
    {
        bool runFFT = false;
        bool useCurrent = false;
        int buttonTop = 0;
        int buttonSplit = 0;
        int buttonRight = 0;
    };

    void onFFTPreviewMouse(int event, int x, int y, int,
                           void *userData)
    {
        if (event != cv::EVENT_LBUTTONDOWN)
        {
            return;
        }

        FFTPreviewActions *actions =
            static_cast<FFTPreviewActions *>(userData);
        if (y < actions->buttonTop || x < 0 ||
            x >= actions->buttonRight)
        {
            return;
        }

        if (x < actions->buttonSplit)
        {
            actions->runFFT = true;
        }
        else
        {
            actions->useCurrent = true;
        }
    }

    bool configureFFTSharpening(cv::Mat &image)
    {
        int frequencySigmaHundredths = static_cast<int>(
            SnakeConstants::DEFAULT_FFT_FREQUENCY_SIGMA * 100.0f);
        int sharpenStrengthTenths = static_cast<int>(
            SnakeConstants::DEFAULT_FFT_SHARPEN_STRENGTH * 10.0f);
        const std::string previewWindow = "GPU FFT Sharpening Preview";
        const int buttonBarHeight = 64;
        const int imageWidth = image.cols;
        const int runButtonRight = imageWidth / 2;
        FFTPreviewActions actions;
        actions.buttonSplit = runButtonRight;
        actions.buttonRight = imageWidth;
        cv::Mat currentImage = image.clone();
        cv::Mat latestFFTImage;

        cv::namedWindow(previewWindow, cv::WINDOW_AUTOSIZE);
        cv::createTrackbar("Frequency sigma x 0.01", previewWindow,
                           &frequencySigmaHundredths, 200);
        cv::createTrackbar("Sharpen strength x 0.1", previewWindow,
                           &sharpenStrengthTenths, 1000);
        cv::setMouseCallback(previewWindow, onFFTPreviewMouse, &actions);

        std::cout << "Adjust the FFT controls, click Run FFT to preview, "
                     "and click Use Current when satisfied. Press Esc to cancel.\n";
        while (true)
        {
            const cv::Mat &previewImage =
                latestFFTImage.empty() ? currentImage : latestFFTImage;
            cv::Mat preview;
            if (previewImage.channels() == 1)
            {
                cv::cvtColor(previewImage, preview, cv::COLOR_GRAY2BGR);
            }
            else if (previewImage.channels() == 4)
            {
                cv::cvtColor(previewImage, preview, cv::COLOR_BGRA2BGR);
            }
            else
            {
                preview = previewImage.clone();
            }

            cv::Mat display(preview.rows + buttonBarHeight, preview.cols,
                            preview.type(), cv::Scalar::all(32));
            preview.copyTo(display(cv::Rect(0, 0, preview.cols, preview.rows)));

            const int buttonY = preview.rows;
            actions.buttonTop = buttonY;
            cv::rectangle(display, cv::Point(0, buttonY),
                          cv::Point(runButtonRight, display.rows - 1),
                          cv::Scalar(50, 120, 50), cv::FILLED);
            cv::rectangle(display, cv::Point(runButtonRight, buttonY),
                          cv::Point(display.cols - 1, display.rows - 1),
                          cv::Scalar(80, 80, 150), cv::FILLED);
            const std::string runLabel = "Run FFT";
            const std::string useLabel = "Use Current";
            int baseline = 0;
            const cv::Size runText = cv::getTextSize(
                runLabel, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
            const cv::Size useText = cv::getTextSize(
                useLabel, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
            cv::putText(display, runLabel,
                        cv::Point(std::max(0, (runButtonRight - runText.width) / 2),
                                  buttonY + (buttonBarHeight + runText.height) / 2),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7,
                        cv::Scalar(255, 255, 255), 2);
            cv::putText(display, useLabel,
                        cv::Point(runButtonRight +
                                      std::max(0, (display.cols - runButtonRight -
                                                      useText.width) / 2),
                                  buttonY + (buttonBarHeight + useText.height) / 2),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7,
                        cv::Scalar(255, 255, 255), 2);

            std::ostringstream settings;
            settings << std::fixed << std::setprecision(2)
                     << "Sigma: "
                     << std::max(1, frequencySigmaHundredths) / 100.0f
                     << "  Strength: " << sharpenStrengthTenths / 10.0f;
            cv::putText(display, settings.str(), cv::Point(12, 28),
                        cv::FONT_HERSHEY_SIMPLEX, 0.65,
                        cv::Scalar(0, 255, 255), 2);
            cv::imshow(previewWindow, display);

            const int key = cv::waitKey(30);
            if (actions.runFFT)
            {
                actions.runFFT = false;
                latestFFTImage = Snake_GPU::sharpenImageFFT(
                    image,
                    std::max(1, frequencySigmaHundredths) / 100.0f,
                    sharpenStrengthTenths / 10.0f);
                if (latestFFTImage.empty())
                {
                    throw std::runtime_error(
                        "GPU FFT image sharpening returned an empty image.");
                }
            }
            if (actions.useCurrent || key == 13 || key == 10)
            {
                currentImage = latestFFTImage.empty()
                                   ? image.clone()
                                   : latestFFTImage;
                break;
            }
            if (key == 27)
            {
                cv::destroyWindow(previewWindow);
                return false;
            }
        }

        cv::destroyWindow(previewWindow);
        image = currentImage;
        return true;
    }
#endif

    struct SnakeResultActions
    {
        bool runAgain = false;
        bool useCurrent = false;
        int imageHeight = 0;
        int imageWidth = 0;
        int buttonHeight = 0;
    };

    void onSnakeResultMouse(int event, int x, int y, int,
                            void *userData)
    {
        if (event != cv::EVENT_LBUTTONDOWN)
        {
            return;
        }

        SnakeResultActions *actions =
            static_cast<SnakeResultActions *>(userData);
        if (x < 0 || x >= actions->imageWidth ||
            y < actions->imageHeight)
        {
            return;
        }

        if (y < actions->imageHeight + actions->buttonHeight)
        {
            actions->runAgain = true;
        }
        else
        {
            actions->useCurrent = true;
        }
    }

    bool showSnakeResult(const cv::Mat &image,
                         const std::vector<cv::Point> &points)
    {
        const std::string resultWindow = "Active Contour Result";
        const int buttonHeight = 60;
        SnakeResultActions actions;
        actions.imageHeight = image.rows;
        actions.imageWidth = image.cols;
        actions.buttonHeight = buttonHeight;

        cv::Mat result;
        if (image.channels() == 1)
        {
            cv::cvtColor(image, result, cv::COLOR_GRAY2BGR);
        }
        else if (image.channels() == 4)
        {
            cv::cvtColor(image, result, cv::COLOR_BGRA2BGR);
        }
        else
        {
            result = image.clone();
        }

        if (points.size() > 1)
        {
            for (size_t i = 0; i < points.size(); ++i)
            {
                cv::line(result, points[i], points[(i + 1) % points.size()],
                         cv::Scalar(0, 255, 0), 2);
                cv::circle(result, points[i], 2,
                           cv::Scalar(0, 0, 255), -1);
            }
        }
        cv::putText(result, "Run again to adjust parameters, or use this result",
                    cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 255), 2);

        const int buttonBarHeight = 2 * buttonHeight;
        cv::Mat display(result.rows + buttonBarHeight, result.cols,
                        result.type(), cv::Scalar::all(32));
        result.copyTo(display(cv::Rect(0, 0, result.cols, result.rows)));
        cv::rectangle(display,
                      cv::Point(0, result.rows),
                      cv::Point(display.cols - 1,
                                result.rows + buttonHeight - 1),
                      cv::Scalar(50, 120, 50), cv::FILLED);
        cv::rectangle(display,
                      cv::Point(0, result.rows + buttonHeight),
                      cv::Point(display.cols - 1, display.rows - 1),
                      cv::Scalar(80, 80, 150), cv::FILLED);
        cv::putText(display, "Adjust & Run Again",
                    cv::Point(12, result.rows + 38),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(255, 255, 255), 2);
        cv::putText(display, "Use Current",
                    cv::Point(12, result.rows + buttonHeight + 38),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(255, 255, 255), 2);

        cv::namedWindow(resultWindow, cv::WINDOW_AUTOSIZE);
        cv::setMouseCallback(resultWindow, onSnakeResultMouse, &actions);
        while (true)
        {
            cv::imshow(resultWindow, display);
            const int key = cv::waitKey(30);
            if (actions.runAgain || key == 'r' || key == 'R')
            {
                cv::destroyWindow(resultWindow);
                return true;
            }
            if (actions.useCurrent || key == 27)
            {
                cv::destroyWindow(resultWindow);
                return false;
            }
        }
    }
}
// Main to run the snake application
int main(int argc, char **argv)
{
    std::string imagePath;
    std::string mode;
    SnakeOptions options;
    // Parse command line arguments
    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        double doubleValue = 0.0;
        int intValue = 0;

        if (arg == "--help")
        {
            std::cout
                << "Usage: snake_app [image] [cpu|gpu] [options]\n"
                << "  --alpha <value>\n"
                << "  --beta <value>\n"
                << "  --gamma <value>\n"
                << "  --balloon <value>\n"
                << "  --window-radius <1-3>\n"
                << "  --resample-interval <iterations>\n"
                << "  --resample-spacing <pixels>\n"
                << "  --initial-spacing <pixels>\n"
                << "  --gaussian-sigma <value>\n"
                << "  --iterations <count>\n";
            return 0;
        }
        else if (arg == "--alpha")
        {
            if (!parseOptionDouble(argc, argv, i, "--alpha", doubleValue))
            {
                return -1;
            }
            options.alpha = doubleValue;
        }
        else if (arg == "--beta")
        {
            if (!parseOptionDouble(argc, argv, i, "--beta", doubleValue))
            {
                return -1;
            }
            options.beta = doubleValue;
        }
        else if (arg == "--gamma")
        {
            if (!parseOptionDouble(argc, argv, i, "--gamma", doubleValue))
            {
                return -1;
            }
            options.gamma = doubleValue;
        }
        else if (arg == "--balloon")
        {
            if (!parseOptionDouble(argc, argv, i, "--balloon", doubleValue))
            {
                return -1;
            }
            options.balloonWeight = doubleValue;
        }
        else if (arg == "--gaussian-sigma")
        {
            if (!parseOptionDouble(argc, argv, i, "--gaussian-sigma", doubleValue))
            {
                return -1;
            }
            options.gaussianSigma = static_cast<float>(doubleValue);
        }
        else if (arg == "--window-radius")
        {
            if (!parseOptionInt(argc, argv, i, "--window-radius", intValue))
            {
                return -1;
            }
            options.windowRadius = intValue;
        }
        else if (arg == "--resample-interval")
        {
            if (!parseOptionInt(argc, argv, i, "--resample-interval", intValue))
            {
                return -1;
            }
            options.resampleInterval = intValue;
        }
        else if (arg == "--resample-spacing")
        {
            if (!parseOptionDouble(argc, argv, i, "--resample-spacing", doubleValue))
            {
                return -1;
            }
            options.resampleSpacing = static_cast<float>(doubleValue);
        }
        else if (arg == "--initial-spacing")
        {
            if (!parseOptionDouble(argc, argv, i, "--initial-spacing", doubleValue))
            {
                return -1;
            }
            options.initialResampleSpacing = static_cast<float>(doubleValue);
        }
        else if (arg == "--iterations")
        {
            if (!parseOptionInt(argc, argv, i, "--iterations", intValue))
            {
                return -1;
            }
            options.maxIterations = intValue;
        }
        else if (arg == "--cpu" || arg == "--gpu" ||
                 arg == "cpu" || arg == "CPU" ||
                 arg == "gpu" || arg == "GPU")
        {
            mode = arg;
        }
        else if (imagePath.empty())
        {
            imagePath = arg;
        }
        else
        {
            std::cerr << "Error: Unknown argument '" << arg << "'\n";
            return -1;
        }
    }
    // If no image path was provided, prompt the user for it
    if (imagePath.empty())
    {
        std::cout << "Enter the path to the image file: ";
        std::getline(std::cin, imagePath);
        if (!imagePath.empty() && imagePath.front() == '"' && imagePath.back() == '"')
        {
            imagePath = imagePath.substr(1, imagePath.size() - 2);
        }
    }
    // Validate options
    if (mode.empty())
    {
        std::cout << "Select execution mode (cpu / gpu) [default: gpu]: ";
        std::getline(std::cin, mode);
    }

    bool useGPU = (mode != "cpu" && mode != "CPU" && mode != "--cpu");

    if (options.windowRadius < SnakeConstants::WINDOW_RADIUS_MIN ||
        options.windowRadius > SnakeConstants::WINDOW_RADIUS_MAX)
    {
        std::cerr << "Error: --window-radius must be between 1 and 3.\n";
        return -1;
    }
    if (options.resampleInterval <= 0 ||
        options.resampleSpacing <= 0.0f ||
        options.initialResampleSpacing <= 0.0f ||
        options.gaussianSigma <= 0.0f ||
        options.maxIterations <= 0)
    {
        std::cerr << "Error: Iteration, spacing, and Gaussian values must be positive.\n";
        return -1;
    }

    // Load the image
    cv::Mat image = cv::imread(imagePath);
    if (image.empty())
    {
        std::cerr << "Error: Could not load image at '" << imagePath << "'\n";
        return -1;
    }

#ifndef NO_GPU
    if (useGPU)
    {
        try
        {
            if (!configureFFTSharpening(image))
            {
                std::cout << "FFT option selection canceled.\n";
                return 0;
            }
        }
        catch (const std::exception &error)
        {
            std::cerr << "Error: FFT image sharpening failed: "
                      << error.what() << '\n';
            return -1;
        }
    }
#endif

    // Select points and tune the snake, allowing repeat runs from the same
    // starting contour until the result is accepted.
    ContourSelector selector;
    std::vector<cv::Point> initialPoints;
    while (true)
    {
        if (!selector.selectPoints(image, initialPoints, options))
        {
            std::cout << "Selection canceled.\n";
            return 0;
        }

        std::vector<cv::Point> resultPoints;
        if (useGPU)
        {
#ifndef NO_GPU
            Snake_GPU snake(
                options.alpha, options.beta, options.gamma,
                options.balloonWeight, options.windowRadius,
                options.resampleInterval, options.resampleSpacing,
                options.initialResampleSpacing, options.gaussianSigma);
            snake.initialize(image, initialPoints);
            snake.run(options.maxIterations);
            resultPoints = snake.getPoints();
#else
            std::cerr << "Error: This executable was built without CUDA/GPU support.\n";
            return -1;
#endif
        }
        else
        {
            Snake_CPU snake(
                options.alpha, options.beta, options.gamma,
                options.balloonWeight, options.windowRadius,
                options.resampleInterval, options.resampleSpacing,
                options.initialResampleSpacing, options.gaussianSigma);
            snake.initialize(image, initialPoints);
            snake.run(options.maxIterations);
            resultPoints = snake.getPoints();
        }

        cv::destroyWindow("Active Contour Evolution");
        if (!showSnakeResult(image, resultPoints))
        {
            break;
        }
    }

    return 0;
}
