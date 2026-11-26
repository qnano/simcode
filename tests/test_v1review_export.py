from simcode.v1net import train_solvetrain as train


def test_finetune_export_and_angles():
    init = dict(base='old.pt', calib='old.zip', p_joint=.5, photon_label='detected',
                model={'n_proj': 4}, psf_template='mean')
    fine = dict(base='new.pt', calib='new.zip', p_joint=.3, photon_label='model',
                init='c.pt', steps=21, psf_template='per_angle')
    cfg = train.effective_recipe(init, fine)
    meta = train.export_metadata(cfg, {'n_proj': 4})
    for key in ('base', 'calib', 'p_joint', 'photon_label', 'psf_template', 'steps'):
        assert meta[key] == fine[key]
    v = dict.fromkeys(('frames', 'head', 'feat', 'bgA', 'det', 'rn2', 'bg_t0'))
    v['angle'] = object()
    assert train.run_readout(lambda *args, **kw: args[-1], None, v, cfg) is v['angle']
