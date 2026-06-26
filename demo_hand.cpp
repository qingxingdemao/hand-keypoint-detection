#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <signal.h>
#include "include/common.hpp"
#include "include/utils.hpp"
#include "smartsoc/ssne_api.h"

volatile sig_atomic_t g_running = 1;

void signal_handler(int signum) {
    if (signum == SIGINT || signum == SIGTERM) {
        g_running = 0;
    }
}

namespace {
bool env_flag(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && std::string(value) == "1";
}
bool low_mem_camera_enabled() {
    return env_flag("HAND_CAMERA_LOW_MEM");
}
bool osd_disabled() {
    return env_flag("HAND_DEMO_DISABLE_OSD");
}
void sleep_us(int us) {
    std::this_thread::sleep_for(std::chrono::microseconds(us));
}
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    printf("==========================================\n");
    printf("  YOLOv8 Hand - 正常实时显示主程序\n");
    printf("==========================================\n");

    int res = ssne_initial();
    if (res != 0) return -1;

    std::array<int, 2> img_s = {720, 1280};  
    std::array<int, 2> crop_s = low_mem_camera_enabled()
        ? std::array<int, 2>{720, 640}
        : std::array<int, 2>{720, 720};
    std::array<int, 2> det_s = {640, 640};   
    const int crop_y_offset = low_mem_camera_enabled() ? 370 : 280;

    IMAGEPROCESSOR img_processor;
    img_processor.Initialize(&img_s);

    YOLOV8HAND detector;
    std::string path_det = "/app_demo/app_assets/models/yolov8n_pose_hand.m1model";
    if (!detector.Initialize(path_det, &crop_s, &det_s)) {
        return -1;
    }

    VISUALIZER visualizer;
    const bool disable_osd = osd_disabled();
    if (!disable_osd) {
        visualizer.Initialize(img_s, "colorLUT.sscl");
    }

    HandDetectionResult result;
    result.Reserve();
    
    ssne_tensor_t img_sensor;
    memset(&img_sensor, 0, sizeof(ssne_tensor_t));

    printf("[INFO] 算法加载完毕，请把手放在屏幕中央测试...\n");
    
    while (g_running) {
        if (!img_processor.GetImage(&img_sensor)) {
            sleep_us(10000); 
            continue;
        }
        
        // 置信度阈值调回正常的 0.45f
        detector.Predict(&img_sensor, &result, 0.35f);
        
        if (!result.boxes.empty()) {
            for (size_t i = 0; i < result.boxes.size(); i++) {
                // 原版坐标下移补偿
                result.boxes[i][1] += crop_y_offset; 
                result.boxes[i][3] += crop_y_offset; 
                for (int k = 0; k < 21; k++) {
                    result.keypoints[i][k].y += crop_y_offset;
                }
            }
            printf("\r>> 👀 成功追踪手部! (锁定 %lu 只)          ", result.boxes.size());
            fflush(stdout);
        } else {
            printf("\r<< 🌫️ 等待手部进入画面...                    ");
            fflush(stdout);
        }
        
        if (!disable_osd) {
            visualizer.Draw(&result);
        }
    }

    printf("\n\n[INFO] 正在安全释放资源...\n");
    detector.Release();
    img_processor.Release();
    if (!disable_osd) {
        visualizer.Release();
    }
    ssne_release();

    return 0;
}