"""Noisy Macro-F1 selection; clean/proxy guards describe promotion eligibility."""

def state0():
    return dict(epoch=1,step=0,global_step=0,phase='train',best_epoch=None,best_noisy=None,
        best_proxy=None,best_proxy_epoch=None,significant_noisy=None,bad_epochs=0,
        elapsed_seconds=0.,totals=dict(loss=0.,audio=0,correct=0,augmented=0,updates=0),groups={})


def select(state,metrics,cfg):
    score=metrics['noisy']['macro_f1'];proxy=metrics['proxy'];epoch=metrics['epoch']
    better=state['best_noisy'] is None or score>state['best_noisy']
    proxy_better=state['best_proxy'] is None or proxy>state['best_proxy']
    if better:state.update(best_noisy=score,best_epoch=epoch)
    if proxy_better:state.update(best_proxy=proxy,best_proxy_epoch=epoch)
    if state['significant_noisy'] is None or score>state['significant_noisy']+cfg['early_stop_min_delta']:
        state.update(significant_noisy=score,bad_epochs=0)
    elif epoch>cfg['warmup_epochs']:state['bad_epochs']+=1
    early=epoch>=cfg['minimum_epochs'] and state['bad_epochs']>=cfg['early_stop_patience']
    return better,proxy_better,early


def qualification(metrics,cfg,reference):
    clean_drop=reference['clean']-metrics['clean']['macro_f1']
    proxy_drop=reference['proxy']-metrics['proxy']
    return dict(clean_drop=clean_drop,proxy_drop=proxy_drop,
        meets_clean_guard=clean_drop<=cfg['clean_guard_max_drop'],
        meets_proxy_guard=proxy_drop<=cfg['proxy_guard_max_drop'],
        eligible_for_promotion=(clean_drop<=cfg['clean_guard_max_drop'] and proxy_drop<=cfg['proxy_guard_max_drop']))
