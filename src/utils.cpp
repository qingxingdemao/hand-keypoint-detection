#include "../include/utils.hpp"
#include <iostream>

void utils::NMS(HandDetectionResult* result, float iou_threshold) {
    if (result->boxes.empty()) return;
    std::vector<int> indices(result->boxes.size());
    for (size_t i = 0; i < indices.size(); ++i) indices[i] = i;

    std::sort(indices.begin(), indices.end(), [&result](int a, int b) {
        return result->scores[a] > result->scores[b];
    });

    std::vector<bool> suppressed(result->boxes.size(), false);
    HandDetectionResult kept_results;

    for (size_t i = 0; i < indices.size(); ++i) {
        int idx1 = indices[i];
        if (suppressed[idx1]) continue;

        kept_results.boxes.push_back(result->boxes[idx1]);
        kept_results.scores.push_back(result->scores[idx1]);
        kept_results.keypoints.push_back(result->keypoints[idx1]);

        for (size_t j = i + 1; j < indices.size(); ++j) {
            int idx2 = indices[j];
            if (suppressed[idx2]) continue;

            float x1 = std::max(result->boxes[idx1][0], result->boxes[idx2][0]);
            float y1 = std::max(result->boxes[idx1][1], result->boxes[idx2][1]);
            float x2 = std::min(result->boxes[idx1][2], result->boxes[idx2][2]);
            float y2 = std::min(result->boxes[idx1][3], result->boxes[idx2][3]);

            float w = std::max(0.0f, x2 - x1);
            float h = std::max(0.0f, y2 - y1);
            float inter = w * h;
            float area1 = (result->boxes[idx1][2] - result->boxes[idx1][0]) * (result->boxes[idx1][3] - result->boxes[idx1][1]);
            float area2 = (result->boxes[idx2][2] - result->boxes[idx2][0]) * (result->boxes[idx2][3] - result->boxes[idx2][1]);
            
            if (inter / (area1 + area2 - inter) > iou_threshold) {
                suppressed[idx2] = true;
            }
        }
    }
    *result = kept_results;
}

void VISUALIZER::Initialize(std::array<int, 2>& in_img_shape, const std::string& bitmap_lut_path) {
    m_width = in_img_shape[0];
    m_height = in_img_shape[1];
    const char* lut_path = nullptr;
    if (!bitmap_lut_path.empty()) {
        m_bitmap_lut_path_full = "/app_demo/app_assets/" + bitmap_lut_path;
        lut_path = m_bitmap_lut_path_full.c_str();
    }
    osd_device.Initialize(m_width, m_height, lut_path);
}

void VISUALIZER::Draw(HandDetectionResult* result) {
    std::vector<sst::device::osd::OsdQuadRangle> quad_rangle_vec;

    for (size_t i = 0; i < result->boxes.size(); i++) {
        sst::device::osd::OsdQuadRangle q;
        // 防死机：强行限制坐标在屏幕内
        float x1 = std::max(0.0f, std::min(719.0f, result->boxes[i][0]));
        float y1 = std::max(0.0f, std::min(1279.0f, result->boxes[i][1]));
        float x2 = std::max(0.0f, std::min(719.0f, result->boxes[i][2]));
        float y2 = std::max(0.0f, std::min(1279.0f, result->boxes[i][3]));

        q.box = { x1, y1, x2, y2 };
        q.color = 1; q.border = 3; q.alpha = fdevice::TYPE_ALPHA75; 
        q.type = fdevice::TYPE_HOLLOW; q.layer_id = DETECTION_LAYER_ID;
        quad_rangle_vec.push_back(q);

        for (int k = 0; k < 21; k++) {
            if (result->keypoints[i][k].conf > 0.3f) {
                float px = result->keypoints[i][k].x;
                float py = result->keypoints[i][k].y;
                if (px >= 2.0f && px <= 717.0f && py >= 2.0f && py <= 1277.0f) {
                    sst::device::osd::OsdQuadRangle pt;
                    pt.box = { px - 2.0f, py - 2.0f, px + 2.0f, py + 2.0f };
                    pt.color = 2; pt.border = 0; pt.alpha = fdevice::TYPE_ALPHA100; 
                    pt.type = fdevice::TYPE_SOLID; pt.layer_id = DETECTION_LAYER_ID;
                    quad_rangle_vec.push_back(pt);
                }
            }
        }
    }
    osd_device.Draw(quad_rangle_vec, DETECTION_LAYER_ID);
}

void VISUALIZER::Release() { osd_device.Release(); }