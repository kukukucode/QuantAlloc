type Area = 'settings' | 'results' | 'chart' | 'search'

const status: Record<Area, string> = {
  settings: '分析条件を読み込んでいます',
  results: '分析結果を読み込んでいます',
  chart: 'グラフを読み込んでいます',
  search: '銘柄を検索しています',
}

export default function LoadingSkeleton({ area }: { area: Area }) {
  return (
    <>
      <span className="visually-hidden" role="status">{status[area]}</span>
      <div className={`loading-skeleton loading-skeleton--${area}`} aria-hidden="true">
        {area === 'settings' && (
          <>
            <div className="skeleton-bar skeleton-bar--label" />
            <div className="skeleton-bar skeleton-bar--input" />
            <div className="skeleton-bar skeleton-bar--label" />
            <div className="skeleton-bar skeleton-bar--input" />
            <div className="skeleton-bar skeleton-bar--input" />
          </>
        )}
        {area === 'results' && (
          <>
            <div className="skeleton-bar skeleton-bar--summary" />
            <div className="skeleton-bar skeleton-bar--score" />
            <div className="skeleton-bar skeleton-bar--table" />
          </>
        )}
        {(area === 'results' || area === 'chart') && <div className="skeleton-bar skeleton-bar--chart chart" />}
        {area === 'search' && (
          <>
            <div className="skeleton-bar skeleton-bar--summary" />
            <div className="skeleton-bar skeleton-bar--summary" />
          </>
        )}
      </div>
    </>
  )
}
