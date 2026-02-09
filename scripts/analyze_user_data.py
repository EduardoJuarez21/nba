
import pandas as pd
import io

# Data provided by the user (converted to CSV format)
csv_data = """id,league,day,kickoff_utc,home,away,market,pick,line,odds,p_hat,ev,result,decision,flags,home_score,away_score
3968,nba,2026-02-08,2026-02-08 00:00:00+00,Wizards,Heat,ML,AWAY,0.0,1.41,0.7459,0.0517,G,BET,HAS_OUT;INJ_SEV2PLUS,101,132
4078,nba,2026-02-08,2026-02-08 00:00:00+00,Wizards,Heat,TOTAL,UNDER,243.5,1.8,0.6837,0.2306,G,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,101,132
4077,nba,2026-02-08,2026-02-08 00:00:00+00,Wizards,Heat,SPREAD,HOME,12.5,1.35,0.62,-0.163,P,NO_BET,HAS_OUT;INJ_SEV2PLUS,101,132
3970,nba,2026-02-08,2026-02-08 00:00:00+00,Wizards,Heat,TOTAL,UNDER,236.0,1.87,0.5153,-0.0365,null,NO_BET,PRIMARY,null,null
3969,nba,2026-02-08,2026-02-08 00:00:00+00,Wizards,Heat,SPREAD,HOME,11.5,1.77,0.6605,0.1691,null,BET,PRIMARY,null,null
3797,nba,2026-02-07,2026-02-07 00:00:00+00,Trail Blazers,Grizzlies,ML,HOME,0.0,1.34,0.5282,-0.2922,G,NO_BET,HAS_OUT;INJ_SEV2PLUS,122,115
3732,nba,2026-02-07,2026-02-07 00:00:00+00,Trail Blazers,Grizzlies,SPREAD,AWAY,9.0,1.91,0.7632,0.4578,G,BET,PRIMARY,122,115
3731,nba,2026-02-07,2026-02-07 00:00:00+00,Trail Blazers,Grizzlies,ML,AWAY,0.0,3.85,0.5032,0.9373,P,NO_BET,PRIMARY,122,115
3733,nba,2026-02-07,2026-02-07 00:00:00+00,Trail Blazers,Grizzlies,TOTAL,UNDER,235.5,1.75,0.593,0.0378,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,122,115
3798,nba,2026-02-07,2026-02-07 00:00:00+00,Trail Blazers,Grizzlies,SPREAD,AWAY,8.5,1.95,0.7253,0.4143,G,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,122,115
4083,nba,2026-02-08,2026-02-08 00:00:00+00,Timberwolves,Clippers,SPREAD,AWAY,9.5,1.91,0.7201,0.3755,G,BET,PRIMARY,96,115
4084,nba,2026-02-08,2026-02-08 00:00:00+00,Timberwolves,Clippers,TOTAL,OVER,222.5,1.92,0.6469,0.242,P,BET,PRIMARY,96,115
3974,nba,2026-02-08,2026-02-08 00:00:00+00,Timberwolves,Clippers,ML,HOME,0.0,1.31,0.5729,-0.2495,P,NO_BET,null,96,115
3975,nba,2026-02-08,2026-02-08 00:00:00+00,Timberwolves,Clippers,SPREAD,AWAY,8.5,1.98,0.6924,0.3709,null,BET,PRIMARY,null,null
3976,nba,2026-02-08,2026-02-08 00:00:00+00,Timberwolves,Clippers,TOTAL,OVER,223.5,1.94,0.6232,0.209,null,BET,PRIMARY,null,null
3710,nba,2026-02-07,2026-02-07 00:00:00+00,Thunder,Rockets,ML,HOME,0.0,1.71,0.6287,0.0752,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,106,112
3711,nba,2026-02-07,2026-02-07 00:00:00+00,Thunder,Rockets,SPREAD,AWAY,7.5,1.52,0.6034,-0.0829,G,NO_BET,HAS_OUT;INJ_SEV2PLUS,106,112
3712,nba,2026-02-07,2026-02-07 00:00:00+00,Thunder,Rockets,TOTAL,OVER,213.0,1.92,0.73,0.4016,G,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,106,112
3778,nba,2026-02-07,2026-02-07 00:00:00+00,Thunder,Rockets,TOTAL,OVER,204.0,1.85,0.8823,0.6323,G,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,106,112
3777,nba,2026-02-07,2026-02-07 00:00:00+00,Thunder,Rockets,SPREAD,HOME,-2.5,1.93,0.5502,0.062,P,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,106,112
3808,nba,2026-02-07,2026-02-07 00:00:00+00,Thunder,Rockets,TOTAL,OVER,205.5,1.8,0.8625,0.5526,G,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,106,112
3728,nba,2026-02-07,2026-02-07 00:00:00+00,Suns,76ers,ML,AWAY,0.0,2.24,0.5129,0.149,G,NO_BET,HAS_OUT;INJ_SEV1;PRIMARY,103,109
3730,nba,2026-02-07,2026-02-07 00:00:00+00,Suns,76ers,TOTAL,OVER,219.5,1.6,0.664,0.0624,P,BET,HAS_OUT;INJ_SEV1;PRIMARY,103,109
3729,nba,2026-02-07,2026-02-07 00:00:00+00,Suns,76ers,SPREAD,AWAY,2.5,1.88,0.5924,0.1138,G,NO_BET,HAS_OUT;INJ_SEV1;PRIMARY,103,109
3713,nba,2026-02-07,2026-02-07 00:00:00+00,Spurs,Mavericks,ML,HOME,0.0,1.28,0.6651,-0.1487,G,NO_BET,HAS_OUT;INJ_SEV2PLUS,138,125
3714,nba,2026-02-07,2026-02-07 00:00:00+00,Spurs,Mavericks,SPREAD,AWAY,10.5,1.95,0.6559,0.279,P,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,138,125
3715,nba,2026-02-07,2026-02-07 00:00:00+00,Spurs,Mavericks,TOTAL,UNDER,233.5,1.75,0.6347,0.1107,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,138,125
4081,nba,2026-02-08,2026-02-08 00:00:00+00,Raptors,Pacers,TOTAL,OVER,225.0,1.91,0.5346,0.0212,G,NO_BET,PRIMARY,122,104
3972,nba,2026-02-08,2026-02-08 00:00:00+00,Raptors,Pacers,SPREAD,AWAY,8.5,1.98,0.6229,0.2334,null,BET,PRIMARY,null,null
3971,nba,2026-02-08,2026-02-08 00:00:00+00,Raptors,Pacers,ML,HOME,0.0,1.31,0.6421,-0.1589,G,NO_BET,null,122,104
4080,nba,2026-02-08,2026-02-08 00:00:00+00,Raptors,Pacers,SPREAD,AWAY,9.5,2.02,0.6528,0.3186,P,BET,PRIMARY,122,104
3973,nba,2026-02-08,2026-02-08 00:00:00+00,Raptors,Pacers,TOTAL,OVER,224.5,1.89,0.547,0.0338,null,NO_BET,PRIMARY,null,null
3708,nba,2026-02-07,2026-02-07 00:00:00+00,Nets,Wizards,SPREAD,AWAY,8.0,1.91,0.6206,0.1853,P,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,127,113
3709,nba,2026-02-07,2026-02-07 00:00:00+00,Nets,Wizards,TOTAL,OVER,217.0,1.92,0.7147,0.3722,G,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,127,113
3774,nba,2026-02-07,2026-02-07 00:00:00+00,Nets,Wizards,SPREAD,AWAY,22.5,1.83,0.93,0.7019,G,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,127,113
3775,nba,2026-02-07,2026-02-07 00:00:00+00,Nets,Wizards,TOTAL,UNDER,236.5,1.93,0.7456,0.439,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,127,113
3707,nba,2026-02-07,2026-02-07 00:00:00+00,Nets,Wizards,ML,HOME,0.0,1.04,0.6322,-0.3425,G,NO_BET,HAS_OUT;INJ_SEV2PLUS,127,113
3717,nba,2026-02-07,2026-02-07 00:00:00+00,Magic,Jazz,SPREAD,AWAY,8.0,1.91,0.6308,0.2049,G,BET,PRIMARY,120,117
3784,nba,2026-02-07,2026-02-07 00:00:00+00,Magic,Jazz,TOTAL,UNDER,237.5,1.75,0.5471,-0.0425,G,NO_BET,PRIMARY,120,117
3716,nba,2026-02-07,2026-02-07 00:00:00+00,Magic,Jazz,ML,HOME,0.0,1.38,0.6164,-0.1494,G,NO_BET,null,120,117
3718,nba,2026-02-07,2026-02-07 00:00:00+00,Magic,Jazz,TOTAL,UNDER,236.5,1.92,0.5227,0.0035,P,BET,PRIMARY,120,117
3727,nba,2026-02-07,2026-02-07 00:00:00+00,Lakers,Warriors,TOTAL,OVER,222.5,1.96,0.6708,0.3147,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,105,99
3726,nba,2026-02-07,2026-02-07 00:00:00+00,Lakers,Warriors,SPREAD,AWAY,3.5,1.75,0.687,0.2022,P,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,105,99
3725,nba,2026-02-07,2026-02-07 00:00:00+00,Lakers,Warriors,ML,AWAY,0.0,2.19,0.5823,0.2752,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,105,99
3793,nba,2026-02-07,2026-02-07 00:00:00+00,Lakers,Warriors,TOTAL,OVER,220.5,1.92,0.7146,0.372,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,105,99
3736,nba,2026-02-07,2026-02-07 00:00:00+00,Kings,Cavaliers,TOTAL,UNDER,244.5,1.34,0.7577,0.0153,P,BET,HAS_OUT;INJ_SEV1,126,132
3735,nba,2026-02-07,2026-02-07 00:00:00+00,Kings,Cavaliers,SPREAD,HOME,11.5,1.91,0.6713,0.2822,G,LEAN,HAS_OUT;INJ_SEV1;PRIMARY,126,132
3734,nba,2026-02-07,2026-02-07 00:00:00+00,Kings,Cavaliers,ML,AWAY,0.0,1.17,0.745,-0.1283,G,NO_BET,HAS_OUT;INJ_SEV2PLUS,126,132
3802,nba,2026-02-07,2026-02-07 00:00:00+00,Kings,Cavaliers,TOTAL,UNDER,234.5,1.96,0.5962,0.1686,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,126,132
3801,nba,2026-02-07,2026-02-07 00:00:00+00,Kings,Cavaliers,SPREAD,HOME,13.5,1.93,0.6598,0.2733,G,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,126,132
3719,nba,2026-02-07,2026-02-07 00:00:00+00,Hawks,Hornets,ML,AWAY,0.0,1.84,0.5525,0.0165,G,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,119,126
3787,nba,2026-02-07,2026-02-07 00:00:00+00,Hawks,Hornets,TOTAL,UNDER,234.5,1.91,0.5849,0.1172,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,119,126
3721,nba,2026-02-07,2026-02-07 00:00:00+00,Hawks,Hornets,TOTAL,UNDER,232.5,1.9,0.5361,0.0185,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,119,126
3720,nba,2026-02-07,2026-02-07 00:00:00+00,Hawks,Hornets,SPREAD,HOME,3.5,1.8,0.558,0.0044,P,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,119,126
3966,nba,2026-02-08,2026-02-08 00:00:00+00,Celtics,Knicks,SPREAD,AWAY,7.5,1.54,0.7049,0.0855,null,LEAN,HAS_OUT;INJ_SEV1,null,null
3967,nba,2026-02-08,2026-02-08 00:00:00+00,Celtics,Knicks,TOTAL,OVER,213.0,1.85,0.7882,0.4582,null,BET,HAS_OUT;INJ_SEV1;PRIMARY,null,null
3965,nba,2026-02-08,2026-02-08 00:00:00+00,Celtics,Knicks,ML,HOME,0.0,13.5,0.525,6.0869,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,89,111
4075,nba,2026-02-08,2026-02-08 00:00:00+00,Celtics,Knicks,TOTAL,OVER,203.5,1.8,0.9186,0.6535,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,89,111
4074,nba,2026-02-08,2026-02-08 00:00:00+00,Celtics,Knicks,SPREAD,HOME,13.5,1.88,0.8798,0.654,P,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,89,111
3724,nba,2026-02-07,2026-02-07 00:00:00+00,Bulls,Nuggets,TOTAL,OVER,232.5,1.85,0.5289,-0.0216,G,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,120,136
3790,nba,2026-02-07,2026-02-07 00:00:00+00,Bulls,Nuggets,TOTAL,UNDER,234.5,1.96,0.5208,0.0208,P,BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,120,136
3722,nba,2026-02-07,2026-02-07 00:00:00+00,Bulls,Nuggets,ML,AWAY,0.0,1.42,0.6785,-0.0366,G,NO_BET,HAS_OUT;INJ_SEV2PLUS,120,136
3723,nba,2026-02-07,2026-02-07 00:00:00+00,Bulls,Nuggets,SPREAD,HOME,7.5,1.95,0.5535,0.0793,P,NO_BET,HAS_OUT;INJ_SEV2PLUS;PRIMARY,120,136
"""

df = pd.read_csv(io.StringIO(csv_data))

# Filter for BETs only
bets = df[df['decision'] == 'BET'].copy()
print(f"\nTotal Bets filtered: {len(bets)}")

# Calculate Profit/Loss
# G = Won, P = Lost, null = Void/Pending.
# Assuming P = Lost for consistency with user comment ("asi nos ha ido" implies some are settled)
# Wait, some have result 'null' but score 'null'. These are pending.
# We should filter for settled bets (result in ['G', 'P'])

settled_bets = bets[bets['result'].isin(['G', 'P'])].copy()
print(f"Settled Bets: {len(settled_bets)}")

def calculate_pnl(row):
    if row['result'] == 'G':
        return row['odds'] - 1.0
    elif row['result'] == 'P':
        return -1.0
    return 0.0

settled_bets['pnl'] = settled_bets.apply(calculate_pnl, axis=1)

total_pnl = settled_bets['pnl'].sum()
roi = (total_pnl / len(settled_bets)) * 100 if len(settled_bets) > 0 else 0
win_rate = (len(settled_bets[settled_bets['result'] == 'G']) / len(settled_bets)) * 100 if len(settled_bets) > 0 else 0

print(f"\n--- Overall Performance (Settled BETs) ---")
print(f"Total PnL: {total_pnl:.2f} units")
print(f"ROI: {roi:.2f}%")
print(f"Win Rate: {win_rate:.2f}% ({len(settled_bets[settled_bets['result'] == 'G'])}/{len(settled_bets)})")

# By Market
print(f"\n--- Performance by Market ---")
for market in settled_bets['market'].unique():
    m_bets = settled_bets[settled_bets['market'] == market]
    m_pnl = m_bets['pnl'].sum()
    m_roi = (m_pnl / len(m_bets)) * 100 if len(m_bets) > 0 else 0
    m_wr = (len(m_bets[m_bets['result'] == 'G']) / len(m_bets)) * 100 if len(m_bets) > 0 else 0
    print(f"{market}: PnL={m_pnl:.2f}, ROI={m_roi:.2f}%, WR={m_wr:.2f}% ({len(m_bets)})")

# By Injury Severity (Flags)
print(f"\n--- Performance by Injury Flags ---")
# Check for 'INJ_SEV2PLUS' vs 'INJ_SEV1' vs None
def get_inj_type(flags):
    if pd.isna(flags): return "NONE"
    if "INJ_SEV2PLUS" in flags: return "SEV2+"
    if "INJ_SEV1" in flags: return "SEV1"
    return "OTHER"

settled_bets['inj_type'] = settled_bets['flags'].apply(get_inj_type)
for inj in settled_bets['inj_type'].unique():
    i_bets = settled_bets[settled_bets['inj_type'] == inj]
    i_pnl = i_bets['pnl'].sum()
    i_roi = (i_pnl / len(i_bets)) * 100 if len(i_bets) > 0 else 0
    print(f"{inj}: PnL={i_pnl:.2f}, ROI={i_roi:.2f}%, Count={len(i_bets)}")

