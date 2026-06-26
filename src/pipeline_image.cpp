#include "../include/common.hpp"
#include <iostream>
#include <string>
#include <unistd.h>
#include <cstdlib>

namespace {
bool low_mem_camera_enabled() {
    const char* value = std::getenv("HAND_CAMERA_LOW_MEM");
    return value != nullptr && std::string(value) == "1";
}
}

void IMAGEPROCESSOR::Initialize(std::array<int, 2>* in_img_shape) 
{
    img_shape = *in_img_shape;      
    
    // 必须保持 SSNE_Y_8，绝不报错
    format_online = SSNE_Y_8;                    

    uint16_t crop_y1 = 280;
    uint16_t crop_y2 = 1000;
    uint16_t out_h = 720;
    if (low_mem_camera_enabled()) {
        crop_y1 = 370;
        crop_y2 = 1010;
        out_h = 640;
        std::cout << "[INFO] HAND_CAMERA_LOW_MEM=1, use 720x640 crop profile\n";
    } else {
        std::cout << "[INFO] use default 720x720 crop profile\n";
    }

    OnlineSetCrop(kPipeline0, 0, 720, crop_y1, crop_y2);  
    OnlineSetOutputImage(kPipeline0, format_online, 720, out_h);  
    
    int res0 = OpenOnlinePipeline(kPipeline0);
    if (res0 != 0) {
        printf("[ERROR] Failed to open online pipeline!\n");
        return;
    }
    printf("[INFO] open online pipe0: %d \n", res0);
}

bool IMAGEPROCESSOR::GetImage(ssne_tensor_t* img_sensor) {
    int capture_code = GetImageData(img_sensor, kPipeline0, kSensor0, 0);
    return (capture_code == 0); 
}

void IMAGEPROCESSOR::Release()
{
    CloseOnlinePipeline(kPipeline0);  
}