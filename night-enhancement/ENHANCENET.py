import csv
import hashlib
import platform
import time, itertools
from datetime import datetime
from pathlib import Path
from dataset import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader
from networks import *
from utils import *
from glob import glob
from PIL import Image
from cv2 import resize
from demo import *
from Net import *

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
]

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_LOGS_ROOT = PROJECT_ROOT / 'logs'
RESULT_FIELDS = [
    'image_id',
    'status',
    'input',
    'enhanced_output',
    'width',
    'height',
    'elapsed_seconds',
    'processing_fps',
    'device',
    'peak_gpu_memory_mb',
    'model',
    'dataset',
    'img_size',
    'weights',
    'weights_sha256',
    'parameter_count',
    'error',
]


class RunLogger(object):
    def __init__(self, run_log):
        self.run_log = Path(run_log)

    def write(self, message, console=True):
        if console:
            print(message, flush=True)
        with self.run_log.open('a', encoding='utf-8') as handle:
            handle.write('%s\n' % message)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def format_seconds(seconds):
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return '%02d:%02d:%02d' % (hours, minutes, seconds)


def append_result(results_file, row):
    results_file = Path(results_file)
    write_header = not results_file.exists()
    with results_file.open('a', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({field: row.get(field, '') for field in RESULT_FIELDS})


def write_config(config_file, args, run_dir, output_dir, model_path, model_metadata):
    lines = [
        'timestamp=%s' % datetime.now().astimezone().isoformat(timespec='seconds'),
        'input_dir=%s' % Path(args.datasetpath).resolve(),
        'run_dir=%s' % run_dir,
        'image_output_dir=%s' % output_dir,
        'model=NightImageEnhancement',
        'model_class=ResnetGenerator',
        'dataset=%s' % args.dataset,
        'img_size=%s' % args.img_size,
        'weights=%s' % model_path,
        'weights_sha256=%s' % model_metadata['weights_sha256'],
        'parameter_count=%s' % model_metadata['parameter_count'],
        'input_normalization=resize_to_img_size_rgb_float32_minus1_to_1',
        'inference_mode=torch.no_grad',
        'device=%s' % args.device,
        'python=%s' % platform.python_version(),
        'pytorch=%s' % torch.__version__,
        'cuda_runtime=%s' % (torch.version.cuda if torch.cuda.is_available() else ''),
        'cudnn=%s' % (torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else ''),
        'gpu=%s' % (torch.cuda.get_device_name(0) if torch.cuda.is_available() and args.device == 'cuda' else ''),
        'opencv=%s' % cv2.__version__,
    ]
    with Path(config_file).open('w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')

class RhoClipper(object):
    def __init__(self, min, max):
        self.clip_min = min
        self.clip_max = max
        assert min < max

    def __call__(self, module):

        if hasattr(module, 'rho'):
            w = module.rho.data
            w = w.clamp(self.clip_min, self.clip_max)
            module.rho.data = w

class ENHANCENET(object) :
    def __init__(self, args):        
        self.model_name = 'ENHANCENET'
        self.result_dir = args.result_dir
        self.dataset = args.dataset
        self.datasetpath = args.datasetpath
        self.iteration = args.iteration
        self.decay_flag = args.decay_flag
        self.batch_size = args.batch_size
        self.print_freq = args.print_freq
        self.save_freq = args.save_freq
        self.lr = args.lr
        self.weight_decay = args.weight_decay
        self.ch = args.ch

        self.adv_weight = args.adv_weight
        self.cycle_weight = args.cycle_weight
        self.identity_weight = args.identity_weight
        self.atten_weight = args.atten_weight
        self.use_decomp_loss = args.use_decomp_loss
        if args.use_decomp_loss == True:
            self.decomp_weight = args.decomp_weight

        self.n_res = args.n_res
        self.n_dis = args.n_dis

        self.img_size = args.img_size
        self.img_ch = args.img_ch

        self.device = args.device
        self.benchmark_flag = args.benchmark_flag
        self.resume = args.resume
        self.im_suf_A = args.im_suf_A
        self.logs_root = Path(getattr(args, 'logs_root', DEFAULT_LOGS_ROOT))
        self.run_dir = getattr(args, 'run_dir', None)
        self.run_name = getattr(args, 'run_name', None)
        self.output_subdir = getattr(args, 'output_subdir', 'images')

        if torch.backends.cudnn.enabled and self.benchmark_flag:
            print('set benchmark !')
            torch.backends.cudnn.benchmark = True
        print("# datasetpath : ", self.datasetpath)
    
    def build_model(self):
        self.test_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
      
        self.testA = ImageFolder(os.path.join(self.datasetpath), self.test_transform)
        self.testA_loader = DataLoader(self.testA, batch_size=1, shuffle=False)
        self.genA2B = ResnetGenerator(input_nc=3, output_nc=3, ngf=self.ch, n_blocks=self.n_res, img_size=self.img_size).to(self.device)
        self.disGA = Discriminator(input_nc=3, ndf=self.ch, n_layers=7).to(self.device)
        self.disLA = Discriminator(input_nc=3, ndf=self.ch, n_layers=5).to(self.device)

    def build_train_model(self):
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.Resize((self.img_size + 30, self.img_size+30)),
            transforms.RandomCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        test_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

        self.trainA = ImageFolder(os.path.join(self.datasetpath, 'trainA'), train_transform)
        self.trainB = ImageFolder(os.path.join(self.datasetpath, 'trainB'), train_transform)
        self.testA  = ImageFolder(os.path.join(self.datasetpath, 'testA'), test_transform)
        self.testB  = ImageFolder(os.path.join(self.datasetpath, 'testB'), test_transform)

        if self.use_decomp_loss:
            self.trainG = ImageFolder(os.path.join(self.datasetpath, 'results_G'), train_transform) 
            # self.trainL = ImageFolder(os.path.join(self.datasetpath, 'results_L'), train_transform) 
            self.trainJ = ImageFolder(os.path.join(self.datasetpath, 'results_J'), train_transform)             

        self.trainA_loader = DataLoader(self.trainA, batch_size=self.batch_size, shuffle=True)
        self.trainB_loader = DataLoader(self.trainB, batch_size=self.batch_size, shuffle=True)
        if self.use_decomp_loss:
            self.trainG_loader = DataLoader(self.trainG, batch_size=self.batch_size, shuffle=False)
            #self.trainL_loader = DataLoader(self.trainL, batch_size=self.batch_size, shuffle=False)
            self.trainJ_loader = DataLoader(self.trainJ, batch_size=self.batch_size, shuffle=False)

        self.testA_loader = DataLoader(self.testA, batch_size=1, shuffle=False)
        self.testB_loader = DataLoader(self.testB, batch_size=1, shuffle=False)

        self.genA2B = ResnetGenerator(input_nc=3, output_nc=3, ngf=self.ch, n_blocks=self.n_res, img_size=self.img_size).to(self.device)
        self.genB2A = ResnetGenerator(input_nc=3, output_nc=3, ngf=self.ch, n_blocks=self.n_res, img_size=self.img_size).to(self.device)
        self.disGA = Discriminator(input_nc=3, ndf=self.ch, n_layers=7).to(self.device)
        self.disGB = Discriminator(input_nc=3, ndf=self.ch, n_layers=7).to(self.device)
        self.disLA = Discriminator(input_nc=3, ndf=self.ch, n_layers=5).to(self.device)
        self.disLB = Discriminator(input_nc=3, ndf=self.ch, n_layers=5).to(self.device)

        self.L1_loss = nn.L1Loss().to(self.device)
        self.MSE_loss = nn.MSELoss().to(self.device)
        self.BCE_loss = nn.BCEWithLogitsLoss().to(self.device)

        self.G_optim = torch.optim.Adam(itertools.chain(self.genA2B.parameters(), self.genB2A.parameters()), lr=self.lr, betas=(0.5, 0.999), weight_decay=self.weight_decay)
        self.D_optim = torch.optim.Adam(itertools.chain(self.disGA.parameters(), self.disGB.parameters(), self.disLA.parameters(), self.disLB.parameters()), lr=self.lr, betas=(0.5, 0.999), weight_decay=self.weight_decay)
        self.Rho_clipper = RhoClipper(0, 1)

    def train(self):
        self.genA2B.train(), self.genB2A.train(), self.disGA.train(), self.disGB.train(), self.disLA.train(), self.disLB.train()
        start_iter = 1
        if self.resume:
            model_list = glob(os.path.join(self.result_dir, self.dataset, 'model', '*.pt'))
            if not len(model_list) == 0:
                model_list.sort()
                print('model_list',model_list)
                start_iter = int(model_list[-1].split('_')[-1].split('.')[0])
                self.load_train(os.path.join(self.result_dir, self.dataset, 'model'), start_iter)
                print(" [*] Load SUCCESS")
                if self.decay_flag and start_iter > (self.iteration // 2):
                    self.G_optim.param_groups[0]['lr'] -= (self.lr / (self.iteration // 2)) * (start_iter - self.iteration // 2)
                    self.D_optim.param_groups[0]['lr'] -= (self.lr / (self.iteration // 2)) * (start_iter - self.iteration // 2)

        # training loop
        print('training start !')
        start_time = time.time()
        for step in range(start_iter, self.iteration + 1):
            if self.decay_flag and step > (self.iteration // 2):
                self.G_optim.param_groups[0]['lr'] -= (self.lr / (self.iteration // 2))
                self.D_optim.param_groups[0]['lr'] -= (self.lr / (self.iteration // 2))

            try:
                real_A, _ = trainA_iter.next()
            except:
                trainA_iter = iter(self.trainA_loader)
                real_A, _ = trainA_iter.next()

            try:
                real_B, _ = trainB_iter.next()
            except:
                trainB_iter = iter(self.trainB_loader)
                real_B, _ = trainB_iter.next()

            real_A, real_B = real_A.to(self.device), real_B.to(self.device)

            if self.use_decomp_loss:
                try:
                    real_G, _ = trainG_iter.next()
                except:
                    trainG_iter = iter(self.trainG_loader)
                    real_G, _ = trainG_iter.next()
                real_G = real_G.to(self.device)
                # try:
                #     real_L, _ = trainL_iter.next()
                # except:
                #     trainL_iter = iter(self.trainL_loader)
                #     real_L, _ = trainL_iter.next()
                # real_L = real_L.to(self.device)
                try:
                    real_J, _ = trainJ_iter.next()
                except:
                    trainJ_iter = iter(self.trainJ_loader)
                    real_J, _ = trainJ_iter.next()
                real_J = real_J.to(self.device)

            self.D_optim.zero_grad()

            fake_A2B, _, _ = self.genA2B(real_A)
            fake_B2A, _, _ = self.genB2A(real_B)

            real_GA_logit, real_GA_cam_logit, _ = self.disGA(real_A)
            real_LA_logit, real_LA_cam_logit, _ = self.disLA(real_A)
            real_GB_logit, real_GB_cam_logit, _ = self.disGB(real_B)
            real_LB_logit, real_LB_cam_logit, _ = self.disLB(real_B)

            fake_GA_logit, fake_GA_cam_logit, _ = self.disGA(fake_B2A)
            fake_LA_logit, fake_LA_cam_logit, _ = self.disLA(fake_B2A)
            fake_GB_logit, fake_GB_cam_logit, _ = self.disGB(fake_A2B)
            fake_LB_logit, fake_LB_cam_logit, _ = self.disLB(fake_A2B)

            D_ad_loss_GA = self.MSE_loss(real_GA_logit, torch.ones_like(real_GA_logit).to(self.device)) + self.MSE_loss(fake_GA_logit, torch.zeros_like(fake_GA_logit).to(self.device))
            D_ad_cam_loss_GA = self.MSE_loss(real_GA_cam_logit, torch.ones_like(real_GA_cam_logit).to(self.device)) + self.MSE_loss(fake_GA_cam_logit, torch.zeros_like(fake_GA_cam_logit).to(self.device))
            D_ad_loss_LA = self.MSE_loss(real_LA_logit, torch.ones_like(real_LA_logit).to(self.device)) + self.MSE_loss(fake_LA_logit, torch.zeros_like(fake_LA_logit).to(self.device))
            D_ad_cam_loss_LA = self.MSE_loss(real_LA_cam_logit, torch.ones_like(real_LA_cam_logit).to(self.device)) + self.MSE_loss(fake_LA_cam_logit, torch.zeros_like(fake_LA_cam_logit).to(self.device))
            D_ad_loss_GB = self.MSE_loss(real_GB_logit, torch.ones_like(real_GB_logit).to(self.device)) + self.MSE_loss(fake_GB_logit, torch.zeros_like(fake_GB_logit).to(self.device))
            D_ad_cam_loss_GB = self.MSE_loss(real_GB_cam_logit, torch.ones_like(real_GB_cam_logit).to(self.device)) + self.MSE_loss(fake_GB_cam_logit, torch.zeros_like(fake_GB_cam_logit).to(self.device))
            D_ad_loss_LB = self.MSE_loss(real_LB_logit, torch.ones_like(real_LB_logit).to(self.device)) + self.MSE_loss(fake_LB_logit, torch.zeros_like(fake_LB_logit).to(self.device))
            D_ad_cam_loss_LB = self.MSE_loss(real_LB_cam_logit, torch.ones_like(real_LB_cam_logit).to(self.device)) + self.MSE_loss(fake_LB_cam_logit, torch.zeros_like(fake_LB_cam_logit).to(self.device))

            D_loss_A = self.adv_weight * (D_ad_loss_GA + D_ad_cam_loss_GA + D_ad_loss_LA + D_ad_cam_loss_LA)
            D_loss_B = self.adv_weight * (D_ad_loss_GB + D_ad_cam_loss_GB + D_ad_loss_LB + D_ad_cam_loss_LB)

            Discriminator_loss = D_loss_A + D_loss_B
            Discriminator_loss.backward()
            self.D_optim.step()

            # Update G
            self.G_optim.zero_grad()

            fake_A2B, fake_A2B_cam_logit, _ = self.genA2B(real_A)
            fake_B2A, fake_B2A_cam_logit, _ = self.genB2A(real_B)

            fake_A2B2A, _, _ = self.genB2A(fake_A2B)
            fake_B2A2B, _, _ = self.genA2B(fake_B2A)

            fake_A2A, fake_A2A_cam_logit, _ = self.genB2A(real_A)
            fake_B2B, fake_B2B_cam_logit, _ = self.genA2B(real_B)

            fake_GA_logit, fake_GA_cam_logit, _ = self.disGA(fake_B2A)
            fake_LA_logit, fake_LA_cam_logit, _ = self.disLA(fake_B2A)
            fake_GB_logit, fake_GB_cam_logit, _ = self.disGB(fake_A2B)
            fake_LB_logit, fake_LB_cam_logit, _ = self.disLB(fake_A2B)

            G_ad_loss_GA = self.MSE_loss(fake_GA_logit, torch.ones_like(fake_GA_logit).to(self.device))
            G_ad_cam_loss_GA = self.MSE_loss(fake_GA_cam_logit, torch.ones_like(fake_GA_cam_logit).to(self.device))
            G_ad_loss_LA = self.MSE_loss(fake_LA_logit, torch.ones_like(fake_LA_logit).to(self.device))
            G_ad_cam_loss_LA = self.MSE_loss(fake_LA_cam_logit, torch.ones_like(fake_LA_cam_logit).to(self.device))
            G_ad_loss_GB = self.MSE_loss(fake_GB_logit, torch.ones_like(fake_GB_logit).to(self.device))
            G_ad_cam_loss_GB = self.MSE_loss(fake_GB_cam_logit, torch.ones_like(fake_GB_cam_logit).to(self.device))
            G_ad_loss_LB = self.MSE_loss(fake_LB_logit, torch.ones_like(fake_LB_logit).to(self.device))
            G_ad_cam_loss_LB = self.MSE_loss(fake_LB_cam_logit, torch.ones_like(fake_LB_cam_logit).to(self.device))

            G_recon_loss_A = self.L1_loss(fake_A2B2A, real_A)
            G_recon_loss_B = self.L1_loss(fake_B2A2B, real_B)

            G_identity_loss_A = self.L1_loss(fake_A2A, real_A)
            G_identity_loss_B = self.L1_loss(fake_B2B, real_B)
            ##Binary Domain-Classifier
            G_cam_loss_A = self.BCE_loss(fake_B2A_cam_logit, torch.ones_like(fake_B2A_cam_logit).to(self.device)) + self.BCE_loss(fake_A2A_cam_logit, torch.zeros_like(fake_A2A_cam_logit).to(self.device))
            G_cam_loss_B = self.BCE_loss(fake_A2B_cam_logit, torch.ones_like(fake_A2B_cam_logit).to(self.device)) + self.BCE_loss(fake_B2B_cam_logit, torch.zeros_like(fake_B2B_cam_logit).to(self.device))

            G_loss_A =  self.adv_weight * (G_ad_loss_GA + G_ad_cam_loss_GA + G_ad_loss_LA + G_ad_cam_loss_LA) + self.cycle_weight * G_recon_loss_A + self.identity_weight * G_identity_loss_A + self.atten_weight * G_cam_loss_A
            G_loss_B = self.adv_weight * (G_ad_loss_GB + G_ad_cam_loss_GB + G_ad_loss_LB + G_ad_cam_loss_LB) + self.cycle_weight * G_recon_loss_B + self.identity_weight * G_identity_loss_B + self.atten_weight * G_cam_loss_B

            if self.use_decomp_loss:
                loss_decomp =  self.L1_loss(fake_A2B, real_J)
                G_loss_A = G_loss_A + self.decomp_weight * loss_decomp

            Generator_loss = G_loss_A + G_loss_B
            Generator_loss.backward()
            self.G_optim.step()

            self.genA2B.apply(self.Rho_clipper)
            self.genB2A.apply(self.Rho_clipper)

            print("[%5d/%5d] time: %4.4f d_loss: %.8f, g_loss: %.8f" % (step, self.iteration, time.time() - start_time, Discriminator_loss, Generator_loss))
            with torch.no_grad(): ##yeying: added 
                if step % self.print_freq == 0:
                    train_sample_num = 5
                    test_sample_num = 5
                    A2B = np.zeros((self.img_size * 4, 0, 3))
                    B2A = np.zeros((self.img_size * 4, 0, 3))

                    self.genA2B.eval(), self.genB2A.eval(), self.disGA.eval(), self.disGB.eval(), self.disLA.eval(), self.disLB.eval()
                    for _ in range(train_sample_num):
                        try:
                            real_A, _ = trainA_iter.next()
                        except:
                            trainA_iter = iter(self.trainA_loader)
                            real_A, _ = trainA_iter.next()

                        try:
                            real_B, _ = trainB_iter.next()
                        except:
                            trainB_iter = iter(self.trainB_loader)
                            real_B, _ = trainB_iter.next()
                        real_A, real_B = real_A.to(self.device), real_B.to(self.device)

                        fake_A2B, _, fake_A2B_heatmap = self.genA2B(real_A)
                        fake_B2A, _, fake_B2A_heatmap = self.genB2A(real_B)

                        fake_A2B2A, _, fake_A2B2A_heatmap = self.genB2A(fake_A2B)
                        fake_B2A2B, _, fake_B2A2B_heatmap = self.genA2B(fake_B2A)

                        fake_A2A, _, fake_A2A_heatmap = self.genB2A(real_A)
                        fake_B2B, _, fake_B2B_heatmap = self.genA2B(real_B)

                        A2B = np.concatenate((A2B, np.concatenate((RGB2BGR(tensor2numpy(denorm(real_A[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_A2A[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_A2B[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_A2B2A[0])))), 0)), 1)

                        B2A = np.concatenate((B2A, np.concatenate((RGB2BGR(tensor2numpy(denorm(real_B[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_B2B[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_B2A[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_B2A2B[0])))), 0)), 1)

                    for _ in range(test_sample_num):
                        try:
                            real_A, _ = testA_iter.next()
                        except:
                            testA_iter = iter(self.testA_loader)
                            real_A, _ = testA_iter.next()

                        try:
                            real_B, _ = testB_iter.next()
                        except:
                            testB_iter = iter(self.testB_loader)
                            real_B, _ = testB_iter.next()
                        real_A, real_B = real_A.to(self.device), real_B.to(self.device)

                        fake_A2B, _, fake_A2B_heatmap = self.genA2B(real_A)
                        fake_B2A, _, fake_B2A_heatmap = self.genB2A(real_B)

                        fake_A2B2A, _, fake_A2B2A_heatmap = self.genB2A(fake_A2B)
                        fake_B2A2B, _, fake_B2A2B_heatmap = self.genA2B(fake_B2A)

                        fake_A2A, _, fake_A2A_heatmap = self.genB2A(real_A)
                        fake_B2B, _, fake_B2B_heatmap = self.genA2B(real_B)

                        A2B = np.concatenate((A2B, np.concatenate((RGB2BGR(tensor2numpy(denorm(real_A[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_A2A[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_A2B[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_A2B2A[0])))), 0)), 1)

                        B2A = np.concatenate((B2A, np.concatenate((RGB2BGR(tensor2numpy(denorm(real_B[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_B2B[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_B2A[0]))),
                                                                   RGB2BGR(tensor2numpy(denorm(fake_B2A2B[0])))), 0)), 1)

                    cv2.imwrite(os.path.join(self.result_dir, self.dataset, 'train_img', 'A2B_%07d.png' % step), A2B * 255.0)
         
                    self.genA2B.train(), self.genB2A.train(), self.disGA.train(), self.disGB.train(), self.disLA.train(), self.disLB.train()

                if step % self.save_freq == 0:
                    self.save(os.path.join(self.result_dir, self.dataset, 'model'), step)

                if step % 1000 == 0:
                    params = {}
                    params['genA2B'] = self.genA2B.state_dict()
                    params['genB2A'] = self.genB2A.state_dict()
                    params['disGA'] = self.disGA.state_dict()
                    params['disGB'] = self.disGB.state_dict()
                    params['disLA'] = self.disLA.state_dict()
                    params['disLB'] = self.disLB.state_dict()
                    torch.save(params, os.path.join(self.result_dir, self.dataset + '_params_latest.pt'))

    def save(self, dir, step):
        params = {}
        params['genA2B'] = self.genA2B.state_dict()
        params['genB2A'] = self.genB2A.state_dict()
        params['disGA'] = self.disGA.state_dict()
        params['disGB'] = self.disGB.state_dict()
        params['disLA'] = self.disLA.state_dict()
        params['disLB'] = self.disLB.state_dict()
        torch.save(params, os.path.join(dir, self.dataset + '_params_%07d.pt' % step))

    def load(self, dir, step):
        params = torch.load(os.path.join(dir, self.dataset + '_params_%07d.pt' % step), map_location=torch.device(self.device))
        self.genA2B.load_state_dict(params['genA2B'])
        self.disGA.load_state_dict(params['disGA'])
        self.disLA.load_state_dict(params['disLA'])

    def load_train(self, dir, step):
        params = torch.load(os.path.join(dir, self.dataset + '_params_%07d.pt' % step))
        self.genA2B.load_state_dict(params['genA2B'])
        self.genB2A.load_state_dict(params['genB2A'])
        self.disGA.load_state_dict(params['disGA'])
        self.disGB.load_state_dict(params['disGB'])
        self.disLA.load_state_dict(params['disLA'])
        self.disLB.load_state_dict(params['disLB'])
        
    def test(self):
        print(os.path.join(self.result_dir, self.dataset, 'model', '*.pt'))
        model_list = glob(os.path.join(self.result_dir, self.dataset, 'model', '*.pt'))
        if not len(model_list) == 0:
            model_list.sort()
            print('model_list',model_list)
            for i in range(-1,0,1):
                iter = int(model_list[i].split('_')[-1].split('.')[0])
                print('iter',iter)
                model_path = os.path.join(self.result_dir, self.dataset, 'model', self.dataset + '_params_%07d.pt' % iter)
                self.load(os.path.join(self.result_dir, self.dataset, 'model'), iter)
                print(" Load SUCCESS")

                self.genA2B.eval()

                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                run_name = self.run_name or 'night_enhancement_%s_%s' % (self.dataset, timestamp)
                run_dir = Path(self.run_dir).resolve() if self.run_dir else (self.logs_root.resolve() / run_name)
                output_dir = run_dir / self.output_subdir
                run_log = run_dir / 'run.log'
                config_file = run_dir / 'config.txt'
                results_file = run_dir / 'results.csv'
                output_dir.mkdir(parents=True, exist_ok=True)
                logger = RunLogger(run_log)

                model_metadata = {
                    'weights': str(Path(model_path).resolve()),
                    'weights_sha256': file_sha256(model_path),
                    'parameter_count': sum(parameter.numel() for parameter in self.genA2B.parameters()),
                }
                write_config(config_file, self, run_dir, output_dir, model_path, model_metadata)

                self.test_list = [os.path.splitext(f) for f in os.listdir(os.path.join(self.datasetpath)) if any(f.endswith(suffix) for suffix in IMG_EXTENSIONS)]
                logger.write('Run directory: %s' % run_dir)
                logger.write('Model: NightImageEnhancement, dataset: %s, device: %s' % (self.dataset, self.device))
                logger.write('Weights: %s' % Path(model_path).resolve())
                logger.write('Images: %d' % len(self.test_list))

                run_started = time.perf_counter()
                success_count = 0
                failure_count = 0
                for n, in_name in enumerate(self.test_list):
                    image_started = time.perf_counter()
                    img_name = in_name[0]
                    img_suf  = in_name[-1]
                    input_path = Path(self.datasetpath) / (img_name + img_suf)
                    output_path = output_dir / ('%s.png' % img_name)
                    logger.write('Predicting: %d / %d, %s' % (n + 1, len(self.test_list), input_path.name))

                    try:
                        if self.device == 'cuda' and torch.cuda.is_available():
                            torch.cuda.reset_peak_memory_stats()

                        img = Image.open(input_path).convert('RGB')
                        img_width, img_height = img.size

                        real_A = (self.test_transform(img).unsqueeze(0)).to(self.device)

                        with torch.no_grad():
                            fake_A2B, _, _ = self.genA2B(real_A)

                        B_fake = RGB2BGR(tensor2numpy(denorm(fake_A2B[0])))
                        B_fake = resize(B_fake, (img_width, img_height))

                        cv2.imwrite(str(output_path), B_fake * 255.0)
                        elapsed = time.perf_counter() - image_started
                        peak_gpu_memory_mb = ''
                        if self.device == 'cuda' and torch.cuda.is_available():
                            peak_gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                        row = {
                            'image_id': img_name,
                            'status': 'success',
                            'input': str(input_path.resolve()),
                            'enhanced_output': str(output_path.resolve()),
                            'width': img_width,
                            'height': img_height,
                            'elapsed_seconds': '%.6f' % elapsed,
                            'processing_fps': '%.6f' % (1.0 / elapsed if elapsed > 0 else 0.0),
                            'device': self.device,
                            'peak_gpu_memory_mb': '%.3f' % peak_gpu_memory_mb if peak_gpu_memory_mb != '' else '',
                            'model': 'NightImageEnhancement',
                            'dataset': self.dataset,
                            'img_size': self.img_size,
                            'error': '',
                        }
                        row.update(model_metadata)
                        append_result(results_file, row)
                        logger.write('[OK] %s -> %s, elapsed_seconds=%.3f' % (input_path.name, output_path, elapsed))
                        success_count += 1
                    except Exception as error:
                        elapsed = time.perf_counter() - image_started
                        row = {
                            'image_id': img_name,
                            'status': 'failed',
                            'input': str(input_path.resolve()),
                            'enhanced_output': str(output_path.resolve()),
                            'elapsed_seconds': '%.6f' % elapsed,
                            'device': self.device,
                            'model': 'NightImageEnhancement',
                            'dataset': self.dataset,
                            'img_size': self.img_size,
                            'error': str(error),
                        }
                        row.update(model_metadata)
                        append_result(results_file, row)
                        logger.write('[FAILED] %s: %s' % (input_path.name, error))
                        failure_count += 1

                run_elapsed = time.perf_counter() - run_started
                logger.write('Total elapsed: %.3f seconds (%s)' % (run_elapsed, format_seconds(run_elapsed)))
                logger.write('Finished: success=%d, failed=%d' % (success_count, failure_count))
                logger.write('Image outputs: %s' % output_dir)
                if failure_count:
                    raise RuntimeError('Night enhancement test failed for %d image(s). See %s' % (failure_count, results_file))
