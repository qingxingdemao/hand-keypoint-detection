#pragma once
#include <vector>
#include <array>
#include <string>
#include "smartsoc/ssne_api.h"

#define MAX_HAND_DETECTIONS 30 

struct KeyPoint { float x, y, conf; };

struct HandDetectionResult {
    std::vector<std::array<float, 4>> boxes;
    std::vector<float> scores;
    std::vector<std::array<KeyPoint, 21>> keypoints; 

    void Clear() { 
        boxes.clear(); 
        scores.clear(); 
        keypoints.clear(); 
    }

    void Reserve() {
        boxes.reserve(MAX_HAND_DETECTIONS);
        scores.reserve(MAX_HAND_DETECTIONS);
        keypoints.reserve(MAX_HAND_DETECTIONS);
    }
};

class IMAGEPROCESSOR {
public:
    void Initialize(std::array<int, 2>* in_img_shape);
    bool GetImage(ssne_tensor_t* img_sensor); 
    void Release();
    std::array<int, 2> img_shape;
private:
    uint8_t format_online;
};

class YOLOV8HAND {
public:
    bool Initialize(std::string& model_path, std::array<int, 2>* in_img_shape, std::array<int, 2>* in_det_shape);
    void Predict(ssne_tensor_t* img_in, HandDetectionResult* result, float conf_threshold = 0.5f);
    void RunDiagnostics(ssne_tensor_t* img);
    bool IsAvailable() const { return !infer_disabled; }
    void Release();
private:
    float decode_dfl(const float* ptr, int c_offset);
    bool CreateInputTensor(uint8_t format);
    bool RunInferenceWithFallback(ssne_tensor_t* img);
    bool FetchOutputs();
    void DumpOutputsOnce();
    void DecodeSingleOutput(const float* out, uint32_t width, uint32_t height, float conf_thresh, HandDetectionResult& res);
    void DecodeSingleStride(const float* cls_ptr, const float* reg_ptr, const float* kpt_ptr, int stride, int H, int W, float conf_thresh, HandDetectionResult& res);
    
    uint16_t model_id = 0;
    std::array<int, 2> img_shape, det_shape; 
    float w_scale, h_scale;
    
    ssne_tensor_t inputs[1];
    uint8_t input_format = SSNE_Y_8;
    int model_input_dtype = -1;
    bool input_format_locked = false;
    int consecutive_infer_failures = 0;
    bool infer_disabled = false;
    ssne_tensor_t outputs[9]; 
    int output_count = 0;
    bool dumped_outputs = false;
    AiPreprocessPipe pipe_offline; 
};
