
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from pathlib import Path
import argparse
import logging

# ロギング設定
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def calculate_max_annualized_yield(df, checkpoint_path, checkpoint_freq=10000):
    """
    OHLCVデータフレームから最大年換算利回りを計算する関数。
    """
    start_index = 0
    results = []

    if os.path.exists(checkpoint_path):
        logging.info(f"チェックポイントファイル {checkpoint_path} を発見。処理を再開します。")
        results_df_checkpoint = pd.read_parquet(checkpoint_path)
        results = results_df_checkpoint.reset_index().to_dict('records')
        last_processed_timestamp = results_df_checkpoint.index[-1]
        
        try:
            start_index = df.index.get_loc(last_processed_timestamp) + 1
        except KeyError:
            logging.warning(f"チェックポイントの最終タイムスタンプ {last_processed_timestamp} がデータフレームに存在しません。最初から処理を開始します。")
            start_index = 0
            results = []
    else:
        logging.info("チェックポイントファイルが見つかりません。最初から処理を開始します。")

    total_rows = len(df)
    progress_bar = tqdm(range(start_index, total_rows), 
                        initial=start_index, 
                        total=total_rows,
                        desc="Calculating Max Yield")

    for i in progress_bar:
        op = df.iloc[i]['op']
        start_time = df.index[i]
        
        progress_bar.set_postfix_str(f"Current: {start_time.strftime('%Y-%m-%d')}")

        future_df = df.iloc[i+1:]
        
        if not future_df.empty:
            time_elapsed_days = pd.Series((future_df.index - start_time).total_seconds() / (24 * 3600), index=future_df.index)
            
            non_zero_time_mask = time_elapsed_days > 0
            if not non_zero_time_mask.any():
                results.append({'timestamp': start_time, 'max_annualized_yield': np.nan, 'time_to_max_yield_days': np.nan})
                continue
                
            future_df = future_df[non_zero_time_mask]
            time_elapsed_days = time_elapsed_days[non_zero_time_mask]

            yields = (future_df['hi'] - op) / op
            
            with np.errstate(over='ignore', invalid='ignore'):
                 annualized_yields = (yields + 1) ** (365 / time_elapsed_days) - 1
            
            # Replace inf with a large number to handle in max()
            annualized_yields.replace([np.inf, -np.inf], np.nan, inplace=True)

            if not annualized_yields.dropna().empty:
                max_yield = annualized_yields.max()
                max_yield_idx = annualized_yields.idxmax()
                time_to_max_yield = time_elapsed_days.loc[max_yield_idx]
                results.append({'timestamp': start_time, 'max_annualized_yield': max_yield, 'time_to_max_yield_days': time_to_max_yield})
            else:
                results.append({'timestamp': start_time, 'max_annualized_yield': np.nan, 'time_to_max_yield_days': np.nan})

        if (i + 1) % checkpoint_freq == 0 and len(results) > 0:
            temp_df = pd.DataFrame(results).set_index('timestamp')
            temp_df.to_parquet(checkpoint_path)

    logging.info("\n全ての計算が完了しました。")
    results_df = pd.DataFrame(results).set_index('timestamp')
    results_df.to_parquet(checkpoint_path)
    logging.info(f"最終結果を {checkpoint_path} に保存しました。")
    return results_df

def main():
    parser = argparse.ArgumentParser(description='Calculate maximum annualized yield from OHLCV data.')
    parser.add_argument('--symbol', type=str, required=True, help='Crypto symbol (e.g., XRP, ETH).')
    parser.add_argument('--input_dir', type=str, default='data/ohlcv', help='Directory containing input Parquet files.')
    parser.add_argument('--output_dir', type=str, default='data/analysis_cache', help='Directory to save analysis results.')
    
    args = parser.parse_args()

    symbol_upper = args.symbol.upper()
    symbol_lower = args.symbol.lower()

    input_dir = Path(args.input_dir)
    
    # Find the latest file matching the symbol pattern
    input_files = list(input_dir.glob(f'df_ohlcv_{symbol_upper}_*.parquet'))
    if not input_files:
        logging.error(f"エラー: 入力ディレクトリ '{args.input_dir}' に {symbol_upper} のファイルが見つかりません。")
        return
    
    input_file_path = max(input_files, key=os.path.getctime)
    logging.info(f"入力ファイル: {input_file_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f'{symbol_lower}_max_anual.parquet'

    try:
        df = pd.read_parquet(input_file_path)
        logging.info(f"{len(df)}行のデータフレームの読み込みが完了しました。")
    except Exception as e:
        logging.error(f"データの読み込み中にエラーが発生しました: {e}")
        return

    calculate_max_annualized_yield(df, checkpoint_path)

if __name__ == '__main__':
    main()
