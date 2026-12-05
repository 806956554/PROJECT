_base_ = ['/home/zjp/PROJECT/Strip-R-CNN-main/configs/oriented_rcnn/oriented_rcnn_r50_fpn_1x_dota_le90.py']

model = dict(
    neck=dict(
        _delete_=True,
        type='CEM_PAFPN_SDP',
        in_channels_list=[256, 512, 1024, 2048],
        out_channels=256)
)