#include "../include/common.hpp"
#include "../include/utils.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <sys/stat.h>  
#include <unistd.h>    
#include <cstdlib>     

inline float fast_sigmoid(float x) { 
    return 1.0f / (1.0f + std::exp(-x)); 
}

float YOLOV8HAND::decode_dfl(const float* ptr, int c_offset) {
    if (!ptr) return 0.f;
    float res = 0.f, sum = 0.f, tmp[16];
    float max_val = -100000.f;
    for (int i = 0; i < 16; i++) {
        float val = ptr[c_offset + i]; 
        if (val > max_val) max_val = val;
    }
    for (int i = 0; i < 16; i++) {
        tmp[i] = std::exp(ptr[c_offset + i] - max_val);
        sum += tmp[i];
    }
    for (int i = 0; i < 16; i++) res += (tmp[i] / sum) * (float)i;
    return res;
}

bool YOLOV8HAND::Initialize(std::string& model_path, std::array<int, 2>* in_img_shape, std::array<int, 2>* in_det_shape) {
    img_shape = *in_img_shape; det_shape = *in_det_shape;
    w_scale = (float)img_shape[0] / det_shape[0];
    h_scale = (float)img_shape[1] / det_shape[1];

    model_id = ssne_loadmodel((char*)model_path.c_str(), SSNE_STATIC_ALLOC);
    if (model_id == 65535) return false;

    // 完美匹配你的 .m1model 格式
    inputs[0] = create_tensor(det_shape[0], det_shape[1], SSNE_RGB, SSNE_BUF_AI);
    
    int model_dtype = -1;
    ssne_get_model_input_dtype(model_id, &model_dtype);
    if (model_dtype != -1) set_data_type(inputs[0], (uint8_t)model_dtype);

    pipe_offline = GetAIPreprocessPipe();
    SetNormalize(pipe_offline, model_id); 
    memset(outputs, 0, sizeof(outputs));
    return true;
}

void YOLOV8HAND::Predict(ssne_tensor_t* img, HandDetectionResult* result, float conf_threshold) {
    result->Clear();
    if (!img || img->data == nullptr || model_id == 65535) return;
    
    // 【核心清洗】：删除了所有瞎搞的 for 循环！
    // 直接让智能管线完成 Y_8 到 RGB 的完美缩放，绝不会有挤压和噪点！
    if (RunAiPreprocessPipe(pipe_offline, *img, inputs[0]) != 0) return;
    if (ssne_inference(model_id, 1, inputs) != 0) return;
    if (ssne_getoutput(model_id, 9, outputs) != 0) return;

    float* cls_ptr[3]; 
    float* reg_ptr[3]; 
    float* kpt_ptr[3];
    for(int i=0; i<3; i++) {
        // =========================================================================
        // 【核心清洗】：100% 还原你最初的黄金指针顺序！
        // 探针数据已证明：0,1,2 才是置信度！3,4,5 才是边界框！
        // 彻底消灭那 30 个乱飞的假手！
        // =========================================================================
        cls_ptr[i] = (float*)get_data(outputs[i]);       // 0, 1, 2 是置信度
        reg_ptr[i] = (float*)get_data(outputs[i+3]);     // 3, 4, 5 是边界框
        kpt_ptr[i] = (float*)get_data(outputs[i+6]);     // 6, 7, 8 是关键点
        
        if (!cls_ptr[i] || !reg_ptr[i] || !kpt_ptr[i]) return;
    }

    DecodeSingleStride(cls_ptr[0], reg_ptr[0], kpt_ptr[0], 8,  80, 80, conf_threshold, *result);
    DecodeSingleStride(cls_ptr[1], reg_ptr[1], kpt_ptr[1], 16, 40, 40, conf_threshold, *result);
    DecodeSingleStride(cls_ptr[2], reg_ptr[2], kpt_ptr[2], 32, 20, 20, conf_threshold, *result);

    if (result->boxes.empty()) return;
    
    utils::NMS(result, 0.45f);
    
    // 还原你原版精准的映射比例
    for (size_t i = 0; i < result->boxes.size(); i++) {
        result->boxes[i][0] *= w_scale; result->boxes[i][1] *= h_scale;
        result->boxes[i][2] *= w_scale; result->boxes[i][3] *= h_scale;
        for (auto& kp : result->keypoints[i]) { 
            kp.x *= w_scale; 
            kp.y *= h_scale; 
        }
    }
}

void YOLOV8HAND::DecodeSingleStride(const float* cls_ptr, const float* reg_ptr, const float* kpt_ptr, int stride, int H, int W, float conf_thresh, HandDetectionResult& res) {
    int grid_size = H * W;

    for (int i = 0; i < grid_size; i++) {
        if (res.boxes.size() >= MAX_HAND_DETECTIONS) break;
        
        float score = cls_ptr[i];
        if (score > 1.0f || score < 0.0f) {
            score = fast_sigmoid(score);
        }
        
        if (score < conf_thresh) continue;

        const float* pixel_reg = reg_ptr + i * 64;
        float l = decode_dfl(pixel_reg, 0);
        float t = decode_dfl(pixel_reg, 16);
        float r = decode_dfl(pixel_reg, 32);
        float b = decode_dfl(pixel_reg, 48);
        
        float gx = (float)(i % W) + 0.5f; 
        float gy = (float)(i / W) + 0.5f;
        
        res.boxes.push_back({(gx-l)*stride, (gy-t)*stride, (gx+r)*stride, (gy+b)*stride});
        res.scores.push_back(score);
        
        std::array<KeyPoint, 21> kpts;
        const float* pixel_kpt = kpt_ptr + i * 63;
        for (int k = 0; k < 21; k++) {
            float kx_val = pixel_kpt[k*3+0];
            float ky_val = pixel_kpt[k*3+1];
            
            kpts[k].x = (kx_val * 2.f - 0.5f + gx) * (float)stride;
            kpts[k].y = (ky_val * 2.f - 0.5f + gy) * (float)stride;
            
            float kconf = pixel_kpt[k*3+2];
            if (kconf > 1.0f || kconf < 0.0f) {
                kconf = fast_sigmoid(kconf);
            }
            kpts[k].conf = kconf;
        }
        res.keypoints.push_back(kpts);
    }
}

void YOLOV8HAND::RunDiagnostics(ssne_tensor_t* img) { /* 探针使命圆满完成 */ }

void YOLOV8HAND::Release() { 
    if(inputs[0].data) release_tensor(inputs[0]); 
    // 绝不再错误释放 outputs，防止崩溃！
    ReleaseAIPreprocessPipe(pipe_offline); 
}