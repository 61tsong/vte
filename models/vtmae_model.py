import numpy as np
import torch
import torch.nn as nn
from pos_embed import get_2d_sincos_pos_embed, get_1d_sincos_pos_embed_from_grid
from timm.models.vision_transformer import PatchEmbed, Block

# ----- VisionTouchMAE model -----
class VisionTouchMAE(nn.Module):
    """
    VisionTouchMAE 同时处理视觉与触觉数据：
      - 视觉数据使用 ViT 的 PatchEmbed 分割后加 2D 正弦余弦位置编码；
      - 触觉数据拆分为压力与弯曲度两组（每张图对应多组序列），各自用 MLP 映射到 embed_dim，并加 1D 正弦余弦位置编码；
      - 三组 token 进行交叉注意力与融合，然后用 MAE 重建输入。
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 embed_dim=1024, depth=24, num_heads=16,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=nn.LayerNorm, norm_pix_loss=False,
                 touch_seq_len=8, pressure_dim=5, bend_dim=6):
        super().__init__()
        
        # ----- vision -----
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        # ----- tactile -----
        self.touch_seq_len = touch_seq_len  # each image vs multiple tactile groups
        self.pressure_dim = pressure_dim
        self.bend_dim = bend_dim
        self.pressure_embed = nn.Sequential(
            nn.Linear(pressure_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim)
        )
        self.bend_embed = nn.Sequential(
            nn.Linear(bend_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim)
        )

        # ----- positional embedding -----
        self.pos_embed_v = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=False)
        self.pos_embed_p = nn.Parameter(torch.zeros(1, touch_seq_len, embed_dim), requires_grad=False)
        self.pos_embed_b = nn.Parameter(torch.zeros(1, touch_seq_len, embed_dim), requires_grad=False)
        self.decoder_pos_embed_v = nn.Parameter(torch.zeros(1, num_patches, decoder_embed_dim), requires_grad=False)
        self.decoder_pos_embed_p = nn.Parameter(torch.zeros(1, touch_seq_len, decoder_embed_dim), requires_grad=False)
        self.decoder_pos_embed_b = nn.Parameter(torch.zeros(1, touch_seq_len, decoder_embed_dim), requires_grad=False)
        
        # ----- mask token -----
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        # ----- cross-attention -----
        # vision -> pressure/bend
        self.cross_attn_v2p = nn.MultiheadAttention(embed_dim, num_heads,
                                                    batch_first=True,
                                                    kdim=embed_dim, vdim=embed_dim)
        self.cross_attn_v2b = nn.MultiheadAttention(embed_dim, num_heads,
                                                    batch_first=True,
                                                    kdim=embed_dim, vdim=embed_dim)
        # pressure/bend -> vision
        self.cross_attn_p2v = nn.MultiheadAttention(embed_dim, num_heads,
                                                    batch_first=True,
                                                    kdim=embed_dim, vdim=embed_dim)
        self.cross_attn_b2v = nn.MultiheadAttention(embed_dim, num_heads,
                                                    batch_first=True,
                                                    kdim=embed_dim, vdim=embed_dim)
        # pressure <-> bend
        self.cross_attn_p2b = nn.MultiheadAttention(embed_dim, num_heads,
                                                    batch_first=True,
                                                    kdim=embed_dim, vdim=embed_dim)
        self.cross_attn_b2p = nn.MultiheadAttention(embed_dim, num_heads,
                                                    batch_first=True,
                                                    kdim=embed_dim, vdim=embed_dim)
        
        # ----- encoder -----
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(depth)
        ])

        self.norm = norm_layer(embed_dim)

        # ----- decoder -----
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(decoder_depth)
        ])

        self.decoder_norm = norm_layer(decoder_embed_dim)

        self.decoder_pred_v = nn.Linear(decoder_embed_dim, patch_size**2 * in_chans, bias=True) # vision decoder
        self.decoder_pred_p = nn.Linear(decoder_embed_dim, pressure_dim, bias=True) # pressure decoder
        self.decoder_pred_b = nn.Linear(decoder_embed_dim, bend_dim, bias=True) # bend decoder

        self.norm_pix_loss = norm_pix_loss
        self.initialize_weights()

    def initialize_weights(self):
        # initialize (and freeze) pos_embed by sin-cos embedding
        # vision
        pos_embed_v = get_2d_sincos_pos_embed(self.pos_embed_v.shape[-1], int(self.patch_embed.num_patches**0.5))
        self.pos_embed_v.data.copy_(torch.from_numpy(pos_embed_v).float().unsqueeze(0))
        # pressure
        pos_embed_p = get_1d_sincos_pos_embed_from_grid(self.pos_embed_p.shape[-1], np.arange(self.touch_seq_len))
        self.pos_embed_p.data.copy_(torch.from_numpy(pos_embed_p).float().unsqueeze(0))
        # bend
        pos_embed_b = get_1d_sincos_pos_embed_from_grid(self.pos_embed_b.shape[-1], np.arange(self.touch_seq_len))
        self.pos_embed_b.data.copy_(torch.from_numpy(pos_embed_b).float().unsqueeze(0))
        # decoder
        decoder_pos_embed_v = get_2d_sincos_pos_embed(self.decoder_pos_embed_v.shape[-1], int(self.patch_embed.num_patches**.5))
        self.decoder_pos_embed_v.data.copy_(torch.from_numpy(decoder_pos_embed_v).float().unsqueeze(0))
        decoder_pos_embed_p = get_1d_sincos_pos_embed_from_grid(self.decoder_pos_embed_p.shape[-1], np.arange(self.touch_seq_len))
        self.decoder_pos_embed_p.data.copy_(torch.from_numpy(decoder_pos_embed_p).float().unsqueeze(0))
        decoder_pos_embed_b = get_1d_sincos_pos_embed_from_grid(self.decoder_pos_embed_b.shape[-1], np.arange(self.touch_seq_len))
        self.decoder_pos_embed_b.data.copy_(torch.from_numpy(decoder_pos_embed_b).float().unsqueeze(0))
        # initialize patch_embed like nn.Linear
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        # initialize mask token
        torch.nn.init.normal_(self.mask_token, std=.02)
        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def patchify(self, img):
        """
        img: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = self.patch_embed.patch_size[0]
        assert img.shape[2] == img.shape[3] and img.shape[2] % p == 0
        h = w = img.shape[2] // p
        x = img.reshape(shape=(img.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(img.shape[0], h * w, p**2 * 3))
        return x
    
    def unpatchify(self, x):
        """
        x: (N, L, patch_size**2 *3)
        img: (N, 3, H, W)
        """
        p = self.patch_embed.patch_size[0]
        h = w = int(x.shape[1]**.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, 3))
        x = torch.einsum('nhwpqc->nchpwq', x)
        img = x.reshape(shape=(x.shape[0], 3, h * p, w * p))
        return img

    def random_masking(self, x, mask_ratio):
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))
        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]
        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore, len_keep

    def forward_encoder(self, img, pressure, bend, mask_ratio_v=0.75, mask_ratio_p=0.5, mask_ratio_b=0.5):
        # embed patches and add pos embed
        # vision
        x_v = self.patch_embed(img) # x_v: [N, num_patches, embed_dim]
        x_v = x_v + self.pos_embed_v
        # pressure + bend
        x_p = self.pressure_embed(pressure)
        x_p = x_p + self.pos_embed_p
        x_b = self.bend_embed(bend)
        x_b = x_b + self.pos_embed_b
        # cross attention
        # vision -> pressure/bend
        x_p_cross, _ = self.cross_attn_v2p(query=x_p, key=x_v, value=x_v)
        x_p = x_p + x_p_cross
        x_b_cross, _ = self.cross_attn_v2b(query=x_b, key=x_v, value=x_v)
        x_b = x_b + x_b_cross
        # pressure <-> bend
        x_p_cross, _ = self.cross_attn_b2p(query=x_p, key=x_b, value=x_b)
        x_p = x_p + x_p_cross
        x_b_cross, _ = self.cross_attn_p2b(query=x_b, key=x_p, value=x_p)
        x_b = x_b + x_b_cross
        # pressure/bend -> vision
        x_v_cross, _ = self.cross_attn_p2v(query=x_v, key=x_p, value=x_p)
        x_v = x_v + x_v_cross
        x_v_cross, _ = self.cross_attn_b2v(query=x_v, key=x_b, value=x_b)
        x_v = x_v + x_v_cross
        # masking: length -> length * mask_ratio
        x_v_masked, mask_v, ids_restore_v, len_keep_v = self.random_masking(x_v, mask_ratio_v)
        x_p_masked, mask_p, ids_restore_p, len_keep_p = self.random_masking(x_p, mask_ratio_p)
        x_b_masked, mask_b, ids_restore_b, len_keep_b = self.random_masking(x_b, mask_ratio_b)
        # concatenate vision, pressure, bend token
        x = torch.cat([x_v_masked, x_p_masked, x_b_masked], dim=1)
        # apply Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x, mask_v, mask_p, mask_b, ids_restore_v, ids_restore_p, ids_restore_b, len_keep_v, len_keep_p, len_keep_b

    def forward_decoder(self, x, ids_restore_v, ids_restore_p, ids_restore_b, len_keep_v, len_keep_p, len_keep_b):
        # embed tokens
        x = self.decoder_embed(x)
        # restore vision
        x_v = x[:, :len_keep_v, :]
        mask_tokens_v = self.mask_token.repeat(x.shape[0], ids_restore_v.shape[1] - len_keep_v, 1)
        x_v_full = torch.cat([x_v, mask_tokens_v], dim=1)
        x_v_full = torch.gather(x_v_full, dim=1, index=ids_restore_v.unsqueeze(-1).repeat(1, 1, x_v.shape[2]))
        # restore pressure
        x_p = x[:, len_keep_v:len_keep_v + len_keep_p, :]
        mask_tokens_p = self.mask_token.repeat(x.shape[0], ids_restore_p.shape[1] - len_keep_p, 1)
        x_p_full = torch.cat([x_p, mask_tokens_p], dim=1)
        x_p_full = torch.gather(x_p_full, dim=1, index=ids_restore_p.unsqueeze(-1).repeat(1, 1, x_p.shape[2]))
        # restore bend
        x_b = x[:, len_keep_v + len_keep_p:, :]
        mask_tokens_b = self.mask_token.repeat(x.shape[0], ids_restore_b.shape[1] - len_keep_b, 1)
        x_b_full = torch.cat([x_b, mask_tokens_b], dim=1)
        x_b_full = torch.gather(x_b_full, dim=1, index=ids_restore_b.unsqueeze(-1).repeat(1, 1, x_b.shape[2]))
        # add pos embed
        x_v_full = x_v_full + self.decoder_pos_embed_v
        x_p_full = x_p_full + self.decoder_pos_embed_p
        x_b_full = x_b_full + self.decoder_pos_embed_b
        # concatenate vision, pressure, bend token
        x_full = torch.cat([x_v_full, x_p_full, x_b_full], dim=1)
        # apply Transformer blocks
        for blk in self.decoder_blocks:
            x_full = blk(x_full)
        x_full = self.decoder_norm(x_full)
        # predictor projection
        v_len = ids_restore_v.shape[1]
        p_len = ids_restore_p.shape[1]
        pred_v = self.decoder_pred_v(x_full[:, :v_len, :])
        pred_p = self.decoder_pred_p(x_full[:, v_len:v_len + p_len, :])
        pred_b = self.decoder_pred_b(x_full[:, v_len + p_len:, :])
        return pred_v, pred_p, pred_b

    def forward_loss(self, img, pressure, bend, pred_v, pred_p, pred_b, mask_v, mask_p, mask_b):
        # vision
        target_v = self.patchify(img)
        if self.norm_pix_loss:
            mean = target_v.mean(dim=-1, keepdim=True)
            var = target_v.var(dim=-1, keepdim=True)
            target_v = (target_v - mean) / (var + 1.e-6)**.5
        loss_v = (pred_v - target_v) ** 2
        loss_v = loss_v.mean(dim=-1)
        loss_v = (loss_v * mask_v).sum() / mask_v.sum()
        # pressure
        target_p = pressure  # pressure: [N, touch_seq_len, pressure_dim]
        loss_p = (pred_p - target_p) ** 2
        loss_p = loss_p.mean(dim=-1)
        loss_p = (loss_p * mask_p).sum() / mask_p.sum()
        # bend
        target_b = bend  # bend: [N, touch_seq_len, bend_dim]
        loss_b = (pred_b - target_b) ** 2
        loss_b = loss_b.mean(dim=-1)
        loss_b = (loss_b * mask_b).sum() / mask_b.sum()
        return loss_v + loss_p + loss_b
        # return alpha*loss_v + beta*loss_p + (1-alpha-beta)*loss_b

    def forward(self, img, pressure, bend, mask_ratio_v=0.75, mask_ratio_p=0.5, mask_ratio_b=0.5):
        tokens, mask_v, mask_p, mask_b, ids_restore_v, ids_restore_p, ids_restore_b, len_keep_v, len_keep_p, len_keep_b = \
            self.forward_encoder(img, pressure, bend, mask_ratio_v, mask_ratio_p, mask_ratio_b)
        pred_v, pred_p, pred_b = self.forward_decoder(tokens, ids_restore_v, ids_restore_p, ids_restore_b,
                                                      len_keep_v, len_keep_p, len_keep_b)
        loss = self.forward_loss(img, pressure, bend, pred_v, pred_p, pred_b, mask_v, mask_p, mask_b)
        return loss, pred_v, pred_p, pred_b, mask_v, mask_p, mask_b

    def reconstruct(self, img, pressure, bend, mask_ratio_v=0.75, mask_ratio_p=0.5, mask_ratio_b=0.5):
        """
        生成重建图像，其中未被mask的patch直接用原始数据，mask部分使用网络预测。
        返回的结果是重新组装好的图像，方便后续可视化。
        """
        self.eval()
        with torch.no_grad():
            # encode and decode
            tokens, mask_v, mask_p, mask_b, ids_restore_v, ids_restore_p, ids_restore_b, len_keep_v, len_keep_p, len_keep_b = \
                self.forward_encoder(img, pressure, bend, mask_ratio_v, mask_ratio_p, mask_ratio_b)
            pred_v, pred_p, pred_b = self.forward_decoder(tokens, ids_restore_v, ids_restore_p, ids_restore_b,
                                                          len_keep_v, len_keep_p, len_keep_b)
            # vision
            mask_v_expanded = mask_v.unsqueeze(-1).expand_as(pred_v)
            composite_v = pred_v * mask_v_expanded + self.patchify(img) * (1 - mask_v_expanded)
            recon_img = self.unpatchify(composite_v)
            # pressure
            mask_p_expanded = mask_p[0].unsqueeze(-1).expand_as(pred_p[0])
            recon_pressure = pred_p[0] * mask_p_expanded + pressure[0] * (1 - mask_p_expanded)
            # bend
            mask_b_expanded = mask_b[0].unsqueeze(-1).expand_as(pred_b[0])
            recon_bend = pred_b[0] * mask_b_expanded + bend[0] * (1 - mask_b_expanded)
        self.train()  # restore train mode
        return recon_img, recon_pressure, recon_bend


        
