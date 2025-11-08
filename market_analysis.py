
import yfinance as yf
import pandas as pd
import numpy as np
from fredapi import Fred
from datetime import datetime, timedelta
import warnings
import os
import sys
warnings.filterwarnings('ignore')

# ==================== 配置 ====================

FRED_API_KEY = os.environ.get('FRED_API_KEY')
if not FRED_API_KEY:
    print("Error: FRED_API_KEY environment variable not set.")
    sys.exit(1)
START_DATE = '2000-01-01'
END_DATE = '2024-12-31'

# 定義歷史熊市

BEAR_MARKETS = [
{'name': '2000-2002 科網泡沫', 'peak': '2000-03-24', 'trough': '2002-10-09', 'drawdown': -0.49},
{'name': '2007-2009 金融危機', 'peak': '2007-10-09', 'trough': '2009-03-09', 'drawdown': -0.57},
{'name': '2020 疫情崩盤', 'peak': '2020-02-19', 'trough': '2020-03-23', 'drawdown': -0.34},
{'name': '2022 升息熊市', 'peak': '2022-01-03', 'trough': '2022-10-13', 'drawdown': -0.25},
]

# 牛市修正（不應觸發）

BULL_CORRECTIONS = [
{'name': '2010-05 歐債危機', 'peak': '2010-04-23', 'trough': '2010-07-02', 'drawdown': -0.16},
{'name': '2011-08 評級下調', 'peak': '2011-04-29', 'trough': '2011-10-03', 'drawdown': -0.194},
{'name': '2015-08 中國股災', 'peak': '2015-05-21', 'trough': '2015-08-25', 'drawdown': -0.12},
{'name': '2018-12 升息恐慌', 'peak': '2018-09-20', 'trough': '2018-12-24', 'drawdown': -0.198},
]

# ==================== 1. 數據擷取層 ====================

class DataFetcher:
    """統一數據下載介面"""
    def __init__(self, fred_api_key=None):
        self.fred = Fred(api_key=fred_api_key) if fred_api_key else None
        self.cache = {}

    def fetch_yahoo(self, ticker, start, end):
        """下載Yahoo Finance數據"""
        cache_key = f"{ticker}_{start}_{end}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        try:
            data = yf.download(ticker, start=start, end=end, progress=False)
            self.cache[cache_key] = data['Close']
            return data['Close']
        except Exception as e:
            print(f"✗ {ticker}: {e}")
            return pd.Series()

    def fetch_fred(self, series_id, start, end):
        """下載FRED數據"""
        if not self.fred:
            return pd.Series()

        cache_key = f"fred_{series_id}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        try:
            data = self.fred.get_series(series_id, start, end)
            self.cache[cache_key] = data
            return data
        except Exception as e:
            print(f"✗ FRED {series_id}: {e}")
            return pd.Series()

    def get_all_market_data(self):
        """下載所有市場數據"""
        print("下載市場數據...")

        tickers = ['SPY', 'QQQ', 'IWM', 'RSP', 'XLU', 'XLP', 'XLY',
                   'XLF', 'XLK', 'TLT', 'HYG', 'LQD', 'GLD', '^VIX']

        all_series = []
        for ticker in tickers:
            series = self.fetch_yahoo(ticker, START_DATE, END_DATE)
            if not series.empty:
                series.name = ticker
                all_series.append(series)
                print(f"✓ {ticker}")

        if not all_series:
            return pd.DataFrame()

        return pd.concat(all_series, axis=1)

    def get_all_fred_data(self):
        """下載所有FRED數據"""
        if not self.fred:
            print("⚠️ 未設置FRED API Key，跳過FRED數據")
            return pd.DataFrame()

        print("\n下載FRED數據...")

        series_map = {
            'DFF': '聯邦基金利率',
            'T10Y2Y': '殖利率曲線',
            'BAMLH0A0HYM2': '高收益債利差',
            'M2SL': 'M2貨幣供應',
            'WILL5000PRFC': 'Wilshire 5000市值', # NOTE: This series has been discontinued
            'GDP': 'GDP',
            'USSLIND': 'LEI領先指標',
            'UMCSENT': '消費者信心',
        }

        data = {}
        for series_id, name in series_map.items():
            series = self.fetch_fred(series_id, START_DATE, END_DATE)
            if not series.empty:
                data[series_id] = series
                print(f"✓ {name}")

        return pd.DataFrame(data)

# ==================== 2. 因子計算層 ====================

class FactorEngine:
    """計算所有預測因子"""
    @staticmethod
    def calculate_valuation_factors(market_data, fred_data):
        """估值因子"""
        factors = pd.DataFrame(index=market_data.index)

        # 巴菲特指標（如果有數據）
        if 'WILL5000PRFC' in fred_data.columns and 'GDP' in fred_data.columns:
            fred_weekly = fred_data.resample('W').last().reindex(market_data.index, method='ffill')
            factors['buffett_indicator'] = (fred_weekly['WILL5000PRFC'] / fred_weekly['GDP'] * 100)

        return factors

    @staticmethod
    def calculate_liquidity_factors(market_data, fred_data):
        """流動性因子"""
        factors = pd.DataFrame(index=market_data.index)

        if fred_data.empty:
            return factors

        fred_weekly = fred_data.resample('W').last().reindex(market_data.index, method='ffill')

        # M2年增率
        if 'M2SL' in fred_weekly.columns:
            factors['m2_yoy'] = fred_weekly['M2SL'].pct_change(52) * 100

        # 殖利率曲線
        if 'T10Y2Y' in fred_weekly.columns:
            factors['yield_curve'] = fred_weekly['T10Y2Y']
            factors['yield_curve_inverted'] = (factors['yield_curve'] < 0).astype(int)

        # 聯邦基金利率變化
        if 'DFF' in fred_weekly.columns:
            factors['fed_rate_change_6m'] = fred_weekly['DFF'].diff(26)

        return factors

    @staticmethod
    def calculate_market_structure_factors(market_data):
        """市場結構因子"""
        factors = pd.DataFrame(index=market_data.index)

        # 市場寬度
        if 'RSP' in market_data.columns and 'SPY' in market_data.columns:
            rsp_spy_ratio = market_data['RSP'] / market_data['SPY']
            factors['breadth_rsp_spy'] = rsp_spy_ratio.pct_change(20) * 100
            factors['breadth_deteriorating'] = (factors['breadth_rsp_spy'] < -5).astype(int)

        # 小型股相對表現
        if 'IWM' in market_data.columns and 'SPY' in market_data.columns:
            iwm_spy_ratio = market_data['IWM'] / market_data['SPY']
            factors['small_cap_relative'] = iwm_spy_ratio.pct_change(20) * 100
            factors['small_cap_weakness'] = (factors['small_cap_relative'] < -10).astype(int)

        # 防禦型板塊強度
        if all(x in market_data.columns for x in ['XLU', 'XLP', 'SPY']):
            xlu_strength = (market_data['XLU'] / market_data['SPY']).pct_change(20)
            xlp_strength = (market_data['XLP'] / market_data['SPY']).pct_change(20)
            factors['defensive_strength'] = (xlu_strength + xlp_strength) * 100
            factors['defensive_surge'] = (factors['defensive_strength'] > 5).astype(int)

        return factors

    @staticmethod
    def calculate_credit_factors(market_data, fred_data):
        """信用市場因子"""
        factors = pd.DataFrame(index=market_data.index)

        # 高收益債表現
        if 'HYG' in market_data.columns:
            factors['hyg_return_10d'] = market_data['HYG'].pct_change(10) * 100
            factors['hyg_collapse'] = (factors['hyg_return_10d'] < -5).astype(int)

        # 信用利差
        if not fred_data.empty and 'BAMLH0A0HYM2' in fred_data.columns:
            fred_weekly = fred_data.resample('W').last().reindex(market_data.index, method='ffill')
            factors['credit_spread'] = fred_weekly['BAMLH0A0HYM2']
            factors['credit_spread_change'] = factors['credit_spread'].diff(5)
            factors['credit_widening'] = (factors['credit_spread_change'] > 0.5).astype(int)

        # LQD/HYG比率（資金逃向安全）
        if all(x in market_data.columns for x in ['LQD', 'HYG']):
            factors['lqd_hyg_ratio'] = market_data['LQD'] / market_data['HYG']
            factors['flight_to_quality'] = (factors['lqd_hyg_ratio'].pct_change(10) > 0.02).astype(int)

        return factors

    @staticmethod
    def calculate_volatility_factors(market_data):
        """波動率因子"""
        factors = pd.DataFrame(index=market_data.index)

        if '^VIX' not in market_data.columns:
            return factors

        vix = market_data['^VIX']

        # VIX水平與趨勢
        factors['vix_level'] = vix
        factors['vix_ma20'] = vix.rolling(20).mean()
        factors['vix_elevated'] = (vix > 25).astype(int)
        factors['vix_rising'] = (vix > factors['vix_ma20']).astype(int)
        factors['vix_trend'] = vix.pct_change(20) * 100

        # VIX持續高檔
        factors['vix_sustained_high'] = ((vix > 25) & (factors['vix_ma20'] > 20)).astype(int)

        return factors

    @staticmethod
    def calculate_technical_factors(market_data):
        """技術指標"""
        factors = pd.DataFrame(index=market_data.index)

        if 'SPY' not in market_data.columns:
            return factors

        spy = market_data['SPY']

        # 移動平均
        ma50 = spy.rolling(50).mean()
        ma200 = spy.rolling(200).mean()

        factors['price_vs_ma50'] = (spy / ma50 - 1) * 100
        factors['price_vs_ma200'] = (spy / ma200 - 1) * 100
        factors['below_ma50'] = (spy < ma50).astype(int)
        factors['below_ma200'] = (spy < ma200).astype(int)
        factors['death_cross'] = (ma50 < ma200).astype(int)

        # 回撤
        rolling_high = spy.expanding().max()
        factors['drawdown'] = (spy / rolling_high - 1) * 100
        factors['distance_from_high'] = (spy / spy.rolling(252).max() - 1) * 100

        # 下跌速度
        factors['decline_speed_10d'] = spy.pct_change(10) * 100
        factors['decline_speed_20d'] = spy.pct_change(20) * 100
        factors['rapid_decline'] = (factors['decline_speed_20d'] < -10).astype(int)

        return factors

    def calculate_all_factors(self, market_data, fred_data):
        """計算所有因子"""
        print("\n計算因子...")

        all_factors = pd.DataFrame(index=market_data.index)

        # 各類因子
        valuation = self.calculate_valuation_factors(market_data, fred_data)
        liquidity = self.calculate_liquidity_factors(market_data, fred_data)
        structure = self.calculate_market_structure_factors(market_data)
        credit = self.calculate_credit_factors(market_data, fred_data)
        volatility = self.calculate_volatility_factors(market_data)
        technical = self.calculate_technical_factors(market_data)

        # 合併
        for df in [valuation, liquidity, structure, credit, volatility, technical]:
            all_factors = all_factors.join(df, how='outer')

        print(f"✓ 計算完成，共{len(all_factors.columns)}個因子")

        return all_factors

# ==================== 3. 評分模型層 ====================

class ScoringModel:
    """頂部預測評分模型"""
    @staticmethod
    def calculate_composite_score(factors):
        """計算綜合評分（0-10）"""
        scores = pd.DataFrame(index=factors.index)
        scores['total'] = 0

        # 只在跌幅>-5%時啟動評分
        if 'drawdown' in factors.columns:
            active = factors['drawdown'] < -5
        else:
            active = pd.Series(True, index=factors.index)

        # === 類別1: 流動性/政策 (0-2分) ===
        score_liquidity = pd.Series(0.0, index=factors.index)

        if 'yield_curve_inverted' in factors.columns:
            score_liquidity += factors['yield_curve_inverted'] * 1

        if 'm2_yoy' in factors.columns:
            score_liquidity += (factors['m2_yoy'] < -5).astype(int) * 1

        scores['score_liquidity'] = score_liquidity.clip(0, 2)

        # === 類別2: 市場結構 (0-2分) ===
        score_structure = pd.Series(0.0, index=factors.index)

        if 'breadth_deteriorating' in factors.columns:
            score_structure += factors['breadth_deteriorating'] * 1

        if 'small_cap_weakness' in factors.columns:
            score_structure += factors['small_cap_weakness'] * 1

        if 'defensive_surge' in factors.columns:
            score_structure += factors['defensive_surge'] * 1

        scores['score_structure'] = score_structure.clip(0, 2)

        # === 類別3: 信用市場 (0-2分) ===
        score_credit = pd.Series(0.0, index=factors.index)

        if 'hyg_collapse' in factors.columns:
            score_credit += factors['hyg_collapse'] * 1

        if 'credit_widening' in factors.columns:
            score_credit += factors['credit_widening'] * 1

        if 'flight_to_quality' in factors.columns:
            score_credit += factors['flight_to_quality'] * 1

        scores['score_credit'] = score_credit.clip(0, 2)

        # === 類別4: 波動率 (0-2分) ===
        score_volatility = pd.Series(0.0, index=factors.index)

        if 'vix_sustained_high' in factors.columns:
            score_volatility += factors['vix_sustained_high'] * 1

        if 'vix_trend' in factors.columns:
            score_volatility += (factors['vix_trend'] > 50).astype(int) * 1

        scores['score_volatility'] = score_volatility.clip(0, 2)

        # === 類別5: 技術/動能 (0-2分) ===
        score_technical = pd.Series(0.0, index=factors.index)

        if 'rapid_decline' in factors.columns:
            score_technical += factors['rapid_decline'] * 1

        if 'death_cross' in factors.columns:
            score_technical += factors['death_cross'] * 1

        scores['score_technical'] = score_technical.clip(0, 2)

        # === 總分 ===
        scores['total'] = (
            scores['score_liquidity'] +
            scores['score_structure'] +
            scores['score_credit'] +
            scores['score_volatility'] +
            scores['score_technical']
        )

        # 只在活躍期間計分
        scores.loc[~active, 'total'] = 0

        return scores

# ==================== 4. 回測驗證層 ====================

class BacktestEngine:
    """回測驗證引擎"""
    @staticmethod
    def evaluate_single_event(scores, event, alert_threshold=7,
                              lookback_weeks=12, max_drawdown=-0.15):
        """評估單一事件的預測效果"""
        peak_date = pd.to_datetime(event['peak'])
        event_name = event['name']

        # 回看期間
        lookback_start = peak_date - timedelta(weeks=lookback_weeks)
        period_scores = scores.loc[lookback_start:peak_date]

        if len(period_scores) == 0:
            return None

        # 查找是否觸發警報
        alerts = period_scores[period_scores['total'] >= alert_threshold]

        if len(alerts) > 0:
            first_alert = alerts.index[0]
            alert_score = alerts['total'].iloc[0]

            # 計算警報時的跌幅（需要市場數據）
            return {
                'event': event_name,
                'peak': peak_date,
                'alert_date': first_alert,
                'alert_score': alert_score,
                'lead_time_days': (peak_date - first_alert).days,
                'success': True
            }
        else:
            return {
                'event': event_name,
                'peak': peak_date,
                'alert_date': None,
                'alert_score': 0,
                'lead_time_days': 0,
                'success': False
            }

    def backtest_all_events(self, scores, market_data,
                            bear_markets, corrections,
                            alert_threshold=7):
        """完整回測所有歷史事件"""
        print("\n" + "="*60)
        print("回測歷史事件")
        print("="*60)

        results = {
            'bear_markets': [],
            'corrections': []
        }

        # 測試熊市（應該觸發）
        print("\n熊市預測（應觸發警報）:")
        print("-"*60)

        for bear in bear_markets:
            result = self.evaluate_single_event(scores, bear, alert_threshold)
            if result:
                results['bear_markets'].append(result)

            status = "✓ 成功" if result['success'] else "✗ 漏報"
            if result['success']:
                print(f"{result['event']:<25} {status}")
                print(f" 警報日期: {result['alert_date'].date()}")
                print(f" 提前時間: {result['lead_time_days']}天")
                print(f" 警報分數: {result['alert_score']:.1f}/10")
            else:
                print(f"{result['event']:<25} {status}")

        # 測試修正（不應觸發）
        print("\n牛市修正（不應觸發）:")
        print("-"*60)

        for correction in corrections:
            result = self.evaluate_single_event(scores, correction, alert_threshold)
            if result:
                results['corrections'].append(result)

            status = "✗ 誤報" if result['success'] else "✓ 正確"
            print(f"{result['event']:<25} {status}")
            if result['success']:
                print(f" 誤報日期: {result['alert_date'].date()}")

        return results

    @staticmethod
    def calculate_metrics(results):
        """計算評估指標"""
        print("\n" + "="*60)
        print("評估指標")
        print("="*60)

        bear_results = results['bear_markets']
        correction_results = results['corrections']

        # 熊市預測準確率
        bear_success = sum(1 for r in bear_results if r['success'])
        bear_total = len(bear_results)
        bear_accuracy = bear_success / bear_total if bear_total > 0 else 0

        print(f"\n熊市預測:")
        print(f" 總數: {bear_total}")
        print(f" 成功: {bear_success}")
        print(f" 準確率: {bear_accuracy:.1%}")

        if bear_success > 0:
            avg_lead_time = np.mean([r['lead_time_days']
                                     for r in bear_results if r['success']])
            print(f" 平均提前: {avg_lead_time:.0f}天")

        # 假陽性率
        false_positives = sum(1 for r in correction_results if r['success'])
        correction_total = len(correction_results)
        false_positive_rate = false_positives / correction_total if correction_total > 0 else 0

        print(f"\n修正期間:")
        print(f" 總數: {correction_total}")
        print(f" 誤報: {false_positives}")
        print(f" 假陽性率: {false_positive_rate:.1%}")

        # 整體評估
        print(f"\n整體評估:")

        if bear_accuracy >= 0.75 and false_positive_rate <= 0.25:
            print("✓✓ 優秀：達到目標標準")
        elif bear_accuracy >= 0.60 and false_positive_rate <= 0.35:
            print("✓ 良好：接近目標，需優化")
        else:
            print("✗ 需改進：未達標準")

        return {
            'bear_accuracy': bear_accuracy,
            'false_positive_rate': false_positive_rate,
            'avg_lead_time': avg_lead_time if bear_success > 0 else 0
        }

# ==================== 5. 報告生成層 ====================

class ReportGenerator:
    """生成詳細分析報告"""
    @staticmethod
    def generate_factor_importance(factors, scores, results):
        """分析各因子重要性"""
        print("\n" + "="*60)
        print("因子重要性分析")
        print("="*60)

        # 找出成功預警的時間點
        success_dates = []
        for result in results['bear_markets']:
            if result['success']:
                success_dates.append(result['alert_date'])

        if len(success_dates) == 0:
            print("無成功預警案例")
            return

        # 分析這些時點的因子特徵
        print("\n成功預警時的關鍵因子:")
        print(f"{'因子':<30} {'平均值':>12} {'出現率':>12}")
        print("-"*60)

        # 檢查哪些二元因子最常觸發
        binary_factors = [col for col in factors.columns
                          if factors[col].dtype in [bool, int]
                          and col not in ['total']]

        for factor in binary_factors[:15]: # 只顯示前15個
            if factor in factors.columns:
                values_at_success = factors.loc[success_dates, factor]
                if len(values_at_success) > 0:
                    avg_value = values_at_success.mean()
                    trigger_rate = (values_at_success > 0).mean()

                    if trigger_rate > 0.3: # 只顯示常觸發的
                        print(f"{factor:<30} {avg_value:>12.2f} {trigger_rate:>11.1%}")

    @staticmethod
    def generate_timeline_analysis(scores, market_data, results):
        """生成時間軸分析"""
        print("\n" + "="*60)
        print("時間軸分析（最近5年警報）")
        print("="*60)

        # 找出所有警報時點
        alerts = scores[scores['total'] >= 7].tail(20)

        if len(alerts) == 0:
            print("最近5年無警報")
            return

        print(f"\n{'Date':<12} {'Score':>6} {'SPY Drawdown':>15} {'Event':>20}")
        print("-" * 60)

        for date, row in alerts.iterrows():
            score = row['total']

            # Find corresponding event
            event_name = "-"
            for result in results['bear_markets'] + results['corrections']:
                if result['alert_date'] and abs((result['alert_date'] - date).days) < 7:
                    event_name = result['event'].split()[0]
                    break

            # Calculate drawdown at the time
            if 'SPY' in market_data.columns:
                spy_peak = market_data['SPY'].loc[:date].max()
                spy_current = market_data['SPY'].loc[date]
                drawdown = (spy_current / spy_peak - 1) * 100
                print(f"{date.date()!s:<12} {score:>6.1f} {drawdown:>14.1f}% {event_name:>20}")

# ==================== 6. 主程式 ====================

def main():
    print("="*70)
    print("市場頂部預測完整回測系統")
    print("="*70)
    # 1. 數據下載
    fetcher = DataFetcher(FRED_API_KEY)
    market_data = fetcher.get_all_market_data()
    fred_data = fetcher.get_all_fred_data()

    # 2. 計算因子
    engine = FactorEngine()
    factors = engine.calculate_all_factors(market_data, fred_data)

    # 3. 生成評分
    print("\n計算預測評分...")
    model = ScoringModel()
    scores = model.calculate_composite_score(factors)

    # 4. 回測驗證
    backtester = BacktestEngine()
    results = backtester.backtest_all_events(
        scores, market_data,
        BEAR_MARKETS, BULL_CORRECTIONS,
        alert_threshold=7
    )

    # 5. 計算指標
    metrics = backtester.calculate_metrics(results)

    # 6. 生成報告
    reporter = ReportGenerator()
    reporter.generate_factor_importance(factors, scores, results)
    reporter.generate_timeline_analysis(scores, market_data, results)

    # 7. 當前狀態
    print("\n" + "="*60)
    print("當前市場狀態")
    print("="*60)

    if len(scores) > 0:
        current_score = scores['total'].iloc[-1]
        recent_scores = scores[['score_liquidity', 'score_structure',
                                'score_credit', 'score_volatility',
                                'score_technical', 'total']].tail(4)

        print(f"\n當前總分: {current_score:.1f}/10")
        print("\n最近4週評分:")
        print(recent_scores)

        if current_score >= 7:
            print("\n🚨 警報：建議降低風險倉位")
        elif current_score >= 5:
            print("\n⚠️ 警戒：密切監控")
        else:
            print("\n✓ 正常：維持策略")

    print("\n" + "="*60)
    print("回測完成")
    print("="*60)

    return {
        'market_data': market_data,
        'factors': factors,
        'scores': scores,
        'results': results,
        'metrics': metrics
    }

if __name__ == "__main__":
    output = main()
