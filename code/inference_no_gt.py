import os
import argparse
import glob
import time
import imageio
import numpy as np
import torch
from model.pwc_recons import PWC_Recons


class Logger:
    def __init__(self, result_dir, filename='inference_log.txt'):
        self.log_file_path = os.path.join(result_dir, filename)
        open_type = 'a' if os.path.exists(self.log_file_path) else 'w'
        self.log_file = open(self.log_file_path, open_type)

    def write_log(self, log):
        print(log)
        self.log_file.write(log + '\n')


class InferenceNoGT:
    def __init__(self, args):
        self.input_path = args.input_path
        self.model_path = args.model_path
        self.result_path = args.result_path
        self.n_seq = args.n_seq
        self.size_must_mode = args.size_must_mode
        self.device = args.device
        self.save_image = args.save_image
        self.border = args.border

        if not os.path.exists(self.result_path):
            os.makedirs(self.result_path)

        time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        infer_flag = args.infer_flag if args.infer_flag != '.' else time_str
        self.result_path = os.path.join(self.result_path, 'infer_{}'.format(infer_flag))
        if not os.path.exists(self.result_path):
            os.makedirs(self.result_path)

        self.logger = Logger(self.result_path, 'inference_log_{}.txt'.format(time_str))
        self.logger.write_log('InferenceNoGT - {}'.format(infer_flag))
        self.logger.write_log('input_path: {}'.format(self.input_path))
        self.logger.write_log('model_path: {}'.format(self.model_path))
        self.logger.write_log('result_path: {}'.format(self.result_path))
        self.logger.write_log('device: {}'.format(self.device))

        self.net = PWC_Recons(
            n_colors=3, n_sequence=5, extra_RBS=3, recons_RBS=20, n_feat=128, scale=4, ksize=13, device=self.device
        )
        self.net.load_state_dict(torch.load(self.model_path), strict=True)
        self.net = self.net.to(self.device)
        self.net.eval()

    def gene_seq(self, img_list, n_seq):
        if self.border:
            half = n_seq // 2
            img_list_temp = img_list[:half]
            img_list_temp.extend(img_list)
            img_list_temp.extend(img_list[-half:])
            img_list = img_list_temp
        seq_list = []
        for i in range(len(img_list) - 2 * (n_seq // 2)):
            seq_list.append(img_list[i:i + n_seq])
        return seq_list

    def numpy2tensor(self, input_seq, rgb_range=1.):
        tensor_list = []
        for img in input_seq:
            img = np.array(img).astype('float64')
            np_transpose = np.ascontiguousarray(img.transpose((2, 0, 1)))
            tensor = torch.from_numpy(np_transpose).float()
            tensor.mul_(rgb_range / 255)
            tensor_list.append(tensor)
        stacked = torch.stack(tensor_list).unsqueeze(0)
        return stacked

    def tensor2numpy(self, tensor, rgb_range=1.):
        rgb_coefficient = 255 / rgb_range
        img = tensor.mul(rgb_coefficient).clamp(0, 255).round()
        img = img[0].data
        img = np.transpose(img.cpu().numpy(), (1, 2, 0)).astype(np.uint8)
        return img

    def infer(self):
        with torch.no_grad():
            video_dirs = sorted([d for d in os.listdir(self.input_path) if os.path.isdir(os.path.join(self.input_path, d))])
            for v in video_dirs:
                input_frames = sorted(glob.glob(os.path.join(self.input_path, v, "*.png")))
                if not input_frames:
                    self.logger.write_log('> {} has no png frames. Skipping.'.format(v))
                    continue

                input_seqs = self.gene_seq(input_frames, n_seq=self.n_seq)
                out_dir = os.path.join(self.result_path, v)
                if not os.path.exists(out_dir):
                    os.makedirs(out_dir)

                for in_seq in input_seqs:
                    start_time = time.time()
                    filename = os.path.basename(in_seq[self.n_seq // 2]).split('.')[0]
                    inputs = [imageio.imread(p) for p in in_seq]

                    h, w, _ = inputs[self.n_seq // 2].shape
                    new_h, new_w = h - h % self.size_must_mode, w - w % self.size_must_mode
                    inputs = [im[:new_h, :new_w, :] for im in inputs]

                    in_tensor = self.numpy2tensor(inputs).to(self.device)
                    preprocess_time = time.time()
                    forward_start_time = time.time()
                    output_dict, _ = self.net({'x': in_tensor, 'mode': 'infer'})
                    forward_time = time.time() - forward_start_time
                    output_img = self.tensor2numpy(output_dict['recons'])
                    postprocess_time = time.time()

                    imageio.imwrite(os.path.join(out_dir, '{}.png'.format(filename)), output_img)
                    self.logger.write_log(
                        '> {}-{} saved pre_time:{:.3}s, forward_time:{:.3}s, post_time:{:.3}s, total_time:{:.3}s'.format(
                            v, filename,
                            preprocess_time - start_time,
                            forward_time,
                            postprocess_time - (preprocess_time + forward_time),
                            postprocess_time - start_time
                        )
                    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inference without ground truth')
    parser.add_argument('--input_path', type=str, required=True, help='folder containing LR video subfolders with png frames')
    parser.add_argument('--model_path', type=str, required=True, help='path to pretrained model')
    parser.add_argument('--result_path', type=str, default='../infer_results', help='where to save outputs')
    parser.add_argument('--infer_flag', type=str, default='.', help='name suffix for this run')
    parser.add_argument('--n_seq', type=int, default=5, help='number of frames used for each inference sample')
    parser.add_argument('--size_must_mode', type=int, default=1, help='input size must mode')
    parser.add_argument('--border', action='store_true', help='restore border images of video if true')
    parser.add_argument('--save_image', action='store_true', default=True, help='save image if true')
    parser.add_argument('--device', type=str, default='cuda', help='device')
    args = parser.parse_args()

    inferencer = InferenceNoGT(args)
    inferencer.infer()
