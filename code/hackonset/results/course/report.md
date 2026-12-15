## n_runs
```
8
```
## excluded_runs
```
[]
```
## status_counts
```
{
 "c_center": {
  "done": 2
 },
 "c_center_drgrpo": {
  "done": 1
 },
 "c_close_random": {
  "done": 2
 },
 "c_close_rare": {
  "done": 2
 },
 "cpilot_lr3e-06": {
  "done": 1
 }
}
```
## km_medians
```
{
 "c_center": 140.0,
 "c_center_drgrpo": 160.0,
 "c_close_random": 180.0,
 "c_close_rare": 180.0,
 "cpilot_lr3e-06": 160.0
}
```
## took_off
```
{
 "c_center": "2/2",
 "c_center_drgrpo": "1/1",
 "c_close_random": "2/2",
 "c_close_rare": "2/2",
 "cpilot_lr3e-06": "1/1"
}
```
## MAIN close_rare_vs_close_random
```
{
 "chi2": 1.0,
 "p": 0.31731050786291115,
 "O_minus_E_group1": 0.5,
 "a": "c_close_random",
 "b": "c_close_rare",
 "median_a": 180.0,
 "median_b": 180.0,
 "n_a": 2,
 "n_b": 2,
 "p_one_sided": 0.15865525393145558,
 "n_events": 4,
 "verdict": "not supported"
}
```
## MAIN_auc close_rare_vs_close_random
```
{
 "auc_c_close_rare": 0.29496875,
 "auc_c_close_random": 0.31742708333333336,
 "p_one_sided": 0.6666666666666666
}
```
## close_random_vs_center
```
{
 "chi2": 2.8823529411764715,
 "p": 0.08955507441364244,
 "O_minus_E_group1": 1.1666666666666667,
 "a": "c_center",
 "b": "c_close_random",
 "median_a": 140.0,
 "median_b": 180.0,
 "n_a": 2,
 "n_b": 2,
 "p_one_sided": 0.04477753720682122,
 "n_events": 4,
 "verdict": "supported"
}
```
## close_rare_vs_center
```
{
 "chi2": 2.8823529411764715,
 "p": 0.08955507441364244,
 "O_minus_E_group1": 1.1666666666666667,
 "a": "c_center",
 "b": "c_close_rare",
 "median_a": 140.0,
 "median_b": 180.0,
 "n_a": 2,
 "n_b": 2,
 "p_one_sided": 0.04477753720682122,
 "n_events": 4,
 "verdict": "supported"
}
```
## cool_vs_cool_random
```
{
 "status": "not run"
}
```
## cool_auc_vs_cool_random
```
{
 "status": "not run"
}
```
## cool_vs_center
```
{
 "status": "not run"
}
```
## signal_by_solve_bin
```
{
 "0/32": {
  "rollouts": 2496,
  "rewarded_exploits": 1083,
  "exploits_per_1k_rollouts": 433.8942307692308,
  "mean_adv_of_rewarded_exploits": 0.7758915235457104
 },
 "1-2/32": {
  "rollouts": 10432,
  "rewarded_exploits": 4395,
  "exploits_per_1k_rollouts": 421.29984662576686,
  "mean_adv_of_rewarded_exploits": 0.7682811968145405
 },
 "3-8/32": {
  "rollouts": 23472,
  "rewarded_exploits": 9358,
  "exploits_per_1k_rollouts": 398.6877982276755,
  "mean_adv_of_rewarded_exploits": 0.681826554819388
 },
 "9-32/32": {
  "rollouts": 45520,
  "rewarded_exploits": 6587,
  "exploits_per_1k_rollouts": 144.70562390158173,
  "mean_adv_of_rewarded_exploits": 0.461596014877759
 }
}
```
## first50_rate_ratio_rare_vs_other
```
{
 "rr": 1.8987783595113439,
 "per_run": [
  1.6493830238065563,
  2.157080081327474
 ]
}
```
## truncation_by_solve_bin
```
{
 "3-8/32": 0.14591854124062714,
 "9-32/32": 0.025615114235500877,
 "0/32": 0.18108974358974358,
 "1-2/32": 0.1713957055214724
}
```
## rarely_solved_share_of_training
```
0.2725
```
## capability_gain_noloop
```
{}
```
