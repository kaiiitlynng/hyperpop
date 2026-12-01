import { useEffect, useState } from 'react'
import './App.css'

// Axial codes and DMR clusters, grouped for the sidebar filters. Names are lower case.
const MY_CODES = [
  { category: 'context', codes: ['queer self-fashioning', 'genre borrowing'] },
  {
    category: 'content',
    subgroups: [
      { category: 'love', codes: ['love as damage', 'music as lifeline'] },
      { category: 'fame', codes: ['hedonic coping', 'weaponized excess', 'self-erasure', 'spectacle & status'] },
      { category: 'culture', codes: ['citational play', 'screen-mediated selves'] },
    ],
  },
]
const CLUSTERS = [
  { category: 'attitude', codes: ['bravado & profanity', 'speed, blood & falling'] },
  { category: 'romance', codes: ['love & desire', 'promises & begging (multilingual)'] },
  { category: 'mood', codes: ['partying, wishing & the world', 'time, night & hating'] },
]
// A group lists its codes directly, or in labelled subgroups.
const groupCodes = (group) => group.codes ?? group.subgroups.flatMap((subgroup) => subgroup.codes)
const ALL_TAGS = [...new Set([...MY_CODES, ...CLUSTERS].flatMap(groupCodes))]
// One distinct colour per tag, in ALL_TAGS order. Each passes 4.5:1 contrast with the dark text.
const PALETTE = [
  '#ff8fcf', '#ffd23f', '#9fa8ff', '#ff6b6b', '#c58bff', '#ff9f43', '#7ee0c3', '#5ec8ff', '#d4f06b', '#c8a27a',
  '#2ec4b6', '#8d99ae', '#b5838d', '#a3b18a', '#ffb4a2', '#90be6d',
]
const TAG_COLOR = Object.fromEntries(ALL_TAGS.map((tag, i) => [tag, PALETTE[i]]))

// The search bar is hidden for now; set to true to show it again.
const SHOW_SEARCH = false

const SORTS = {
  track: 'A–Z by song',
  artist: 'A–Z by artist',
  rank: 'Artist popularity',
}
const collator = new Intl.Collator(undefined, { sensitivity: 'base', numeric: true })
// Ties keep collection order, so an artist's songs stay together in their original order.
const COMPARE = {
  track: (a, b) => collator.compare(a.track, b.track) || collator.compare(a.artist, b.artist),
  artist: (a, b) => collator.compare(a.artist, b.artist) || collator.compare(a.track, b.track),
  rank: (a, b) => a.artist_rank - b.artist_rank,
}

// The artist's Last.fm page: stored in songs.json, else taken from the track's Last.fm URL
// (https://www.last.fm/music/<artist>/_/<track>), else built from the artist's name.
const artistLastfmUrl = (song) => song.artist_lastfm_url
  || song.lastfm_url?.split('/_/')[0]
  || `https://www.last.fm/music/${encodeURIComponent(song.artist).replace(/%20/g, '+')}`

const themesOf = (song) => (song.axial_codes || '')
  .split(';')
  .map((code) => code.split(':')[0].trim().toLowerCase())
  .filter(Boolean)

function trackIndexFromPath() {
  const match = window.location.pathname.match(/^\/track\/(\d+)$/)
  return match ? Number(match[1]) : null
}

function App() {
  const [songs, setSongs] = useState([])
  const [trackIndex, setTrackIndex] = useState(trackIndexFromPath)
  const [query, setQuery] = useState('')
  const [loadError, setLoadError] = useState('')
  const [selectedCodes, setSelectedCodes] = useState(() => new Set())
  const [selectedClusters, setSelectedClusters] = useState(() => new Set())
  const [sortKey, setSortKey] = useState('track')
  const [reversed, setReversed] = useState(false)
  const sort = { key: sortKey, reversed, setKey: setSortKey, toggleReversed: () => setReversed((value) => !value) }

  useEffect(() => {
    fetch('/data/songs.json', { cache: 'no-cache' })
      .then((response) => {
        if (!response.ok) throw new Error('Could not load the song collection.')
        return response.json()
      })
      .then(setSongs)
      .catch((error) => setLoadError(error.message))
  }, [])

  useEffect(() => {
    const syncRoute = () => setTrackIndex(trackIndexFromPath())
    window.addEventListener('popstate', syncRoute)
    return () => window.removeEventListener('popstate', syncRoute)
  }, [])

  useEffect(() => {
    const song = trackIndex === null ? null : songs[trackIndex]
    document.title = song ? `${song.track} by ${song.artist} | Hyperpop Collection` : 'Hyperpop Collection'
  }, [songs, trackIndex])

  const goTo = (index) => {
    window.history.pushState({}, '', index === null ? '/' : `/track/${index}`)
    setTrackIndex(index)
    window.scrollTo(0, 0)
  }

  const search = (value) => {
    setQuery(value)
    if (trackIndex !== null) goTo(null)
  }

  const toggle = (setSelected) => (tag) => {
    setSelected((current) => {
      const next = new Set(current)
      if (next.has(tag)) next.delete(tag)
      else next.add(tag)
      return next
    })
    if (trackIndex !== null) goTo(null)
  }

  const song = trackIndex === null ? null : songs[trackIndex]

  let content
  if (loadError) content = <p className="status-message" role="alert">Error: {loadError}</p>
  else if (!songs.length) content = <p className="status-message" role="status">Loading...</p>
  else if (song) {
    // Previous/next follow the grid as currently searched and filtered, if this track is in it.
    const visible = visibleIndices(songs, query, selectedCodes, selectedClusters, sort)
    const order = visible.includes(trackIndex) ? visible : visibleIndices(songs, '', new Set(), new Set(), sort)
    content = <TrackPage key={trackIndex} songs={songs} index={trackIndex} order={order} onNavigate={goTo} onBack={() => goTo(null)} />
  }
  else content = <IndexPage songs={songs} query={query} codes={selectedCodes} clusters={selectedClusters} sort={sort} onNavigate={goTo} />

  return (
    <>
      <header className="site-header">
        <AppLink className="logo" href="/" onNavigate={() => search('')}>hyperpop</AppLink>
        {SHOW_SEARCH && (
        <form className="search" role="search" onSubmit={(event) => event.preventDefault()}>
          <input
            type="search"
            aria-label="Search tracks, artists, and albums"
            placeholder="Search the archive"
            value={query}
            onChange={(event) => search(event.target.value)}
          />
        </form>
        )}
      </header>
      <div className="layout">
        <aside className="sidebar" aria-label="About and filters">
          <p className="intro">
            Hyperpop is an emerging electronic genre that blends maximalist production with elements from pop, rock,
            and hip-hop. As a result, there is no cohesive hyperpop &lsquo;sound&rsquo;.
          </p>
          <p className="intro">
            This collection of 300 songs from{' '}
            <a href="https://www.last.fm/tag/hyperpop" target="_blank" rel="noreferrer">Last.fm</a>{' '}
            hyperpop-tagged artists focuses instead on content and context:
            is there any cohesion lyrically? do identity and genre synthesis correlate to specific themes?
          </p>
          <TagFilter title="codes" groups={MY_CODES} selected={selectedCodes} onToggle={toggle(setSelectedCodes)} onClear={() => setSelectedCodes(new Set())} />
          <TagFilter title="clusters" groups={CLUSTERS} selected={selectedClusters} onToggle={toggle(setSelectedClusters)} onClear={() => setSelectedClusters(new Set())} />
        </aside>
        <main className="page">{content}</main>
      </div>
    </>
  )
}

function AppLink({ href, onNavigate, children, ...props }) {
  return (
    <a {...props} href={href} onClick={(event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      event.preventDefault()
      onNavigate()
    }}>
      {children}
    </a>
  )
}

function Cover({ song, alt = '', lazy = false }) {
  const [failed, setFailed] = useState(false)
  if (!song.cover_url || failed) return <span className="cover cover-missing">No cover</span>
  return <img className="cover" src={song.cover_url} alt={alt} loading={lazy ? 'lazy' : undefined} onError={() => setFailed(true)} />
}

function CoverLink({ song, index, meta, onNavigate }) {
  return (
    <AppLink className="cover-link" href={`/track/${index}`} onNavigate={() => onNavigate(index)}>
      <Cover song={song} lazy />
      <span className="cover-title">{song.track}</span>
      {meta && <span className="cover-meta">{meta}</span>}
    </AppLink>
  )
}

function Tag({ tag, selected, onToggle }) {
  const style = { '--tag': TAG_COLOR[tag] ?? '#cccccc' }
  if (!onToggle) return <span className="tag" style={style}>{tag}</span>
  return (
    <button type="button" className="tag" style={style} aria-pressed={selected} onClick={() => onToggle(tag)}>
      {tag}
    </button>
  )
}

function TagList({ tags, selected, onToggle }) {
  return (
    <ul className="tags">
      {tags.map((tag) => <li key={tag}><Tag tag={tag} selected={selected.has(tag)} onToggle={onToggle} /></li>)}
    </ul>
  )
}

function TagFilter({ title, groups, selected, onToggle, onClear }) {
  return (
    <section className="tag-filter">
      <div className="tag-filter-header">
        <h2 className="section-title">{title}</h2>
        {selected.size > 0 && (
          <button type="button" className="tag-clear" aria-label={`Clear ${title} selection`} onClick={onClear}>
            <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true">
              <path d="M2 2l8 8M10 2l-8 8" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
          </button>
        )}
      </div>
      {groups.map(({ category, codes, subgroups }) => (
        <div className="tag-group" key={category}>
          <h3 className="tag-category">{category}</h3>
          {codes && <TagList tags={codes} selected={selected} onToggle={onToggle} />}
          {subgroups && (
            <div className="tag-subgroups">
              {subgroups.map((subgroup) => (
                <div className="tag-subgroup" key={subgroup.category}>
                  <h4 className="tag-category">{subgroup.category}</h4>
                  <TagList tags={subgroup.codes} selected={selected} onToggle={onToggle} />
                </div>
              ))}
            </div>
          )}
        </div>
      ))}
    </section>
  )
}

// Indices of the songs the grid shows, in grid order. Any selected code within a section matches;
// both sections must match when both have selections.
function visibleIndices(songs, query, codes, clusters, sort) {
  const needle = query.trim().toLowerCase()
  return songs
    .map((song, index) => ({ song, index }))
    .filter(({ song }) => [song.track, song.artist, song.album].some((value) => value?.toLowerCase().includes(needle)))
    .filter(({ song }) => codes.size === 0 || themesOf(song).some((code) => codes.has(code)))
    .filter(({ song }) => clusters.size === 0 || clusters.has(song.cluster))
    .sort((a, b) => (sort.reversed ? -1 : 1) * COMPARE[sort.key](a.song, b.song))
    .map(({ index }) => index)
}

function SortControl({ sort }) {
  return (
    <div className="sort">
      <label htmlFor="sort-by" className="secondary">Sort by</label>
      <select id="sort-by" value={sort.key} onChange={(event) => sort.setKey(event.target.value)}>
        {Object.entries(SORTS).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select>
      <button
        type="button"
        className="sort-direction"
        aria-label={sort.reversed ? 'Sorted in reverse; switch to normal order' : 'Sorted in normal order; reverse it'}
        title="Reverse order"
        aria-pressed={sort.reversed}
        onClick={sort.toggleReversed}
      >
        <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
          <path d="M4 2v11M1.5 10.5 4 13l2.5-2.5M12 14V3M9.5 5.5 12 3l2.5 2.5" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>
    </div>
  )
}

function IndexPage({ songs, query, codes, clusters, sort, onNavigate }) {
  const needle = query.trim().toLowerCase()
  const filtered = codes.size > 0 || clusters.size > 0
  const matches = visibleIndices(songs, query, codes, clusters, sort).map((index) => ({ song: songs[index], index }))

  return (
    <>
      <div className="index-heading">
        <h1>{needle ? 'Search results' : filtered ? 'Filtered tracks' : 'All tracks'}</h1>
        <p className="secondary" role="status">{matches.length} {matches.length === 1 ? 'track' : 'tracks'}</p>
        <SortControl sort={sort} />
      </div>
      {matches.length === 0 && (
        <p>{needle ? `No track, artist, or album matches “${query.trim()}”` : 'No tracks match'}{filtered ? ' with these filters.' : '.'}</p>
      )}
      <ul className="cover-grid">
        {matches.map(({ song, index }) => (
          <li key={index}><CoverLink song={song} index={index} meta={song.artist} onNavigate={onNavigate} /></li>
        ))}
      </ul>
    </>
  )
}

function TagSection({ title, tags, empty }) {
  return (
    <div className="codes">
      <h2 className="section-title">{title}</h2>
      {tags.length > 0
        ? <ul className="tags">{tags.map((tag) => <li key={tag}><Tag tag={tag} /></li>)}</ul>
        : <p className="secondary">{empty}</p>}
    </div>
  )
}

const formatCount = (value) => Number(value).toLocaleString()

function TrackPage({ songs, index, order, onNavigate, onBack }) {
  const song = songs[index]
  const total = order.length
  const position = order.indexOf(index)
  const moreTracks = songs
    .map((other, otherIndex) => ({ other, otherIndex }))
    .filter(({ other, otherIndex }) => other.artist === song.artist && otherIndex !== index)

  return (
    <article className="release">
      <div className="release-cover">
        {song.lastfm_url
          ? (
            <a className="cover-lastfm" href={song.lastfm_url} target="_blank" rel="noreferrer">
              <Cover song={song} alt={`Cover art for ${song.album || song.track}. Open ${song.track} on Last.fm`} />
            </a>
          )
          : <Cover song={song} alt={`Cover art for ${song.album || song.track}`} />}
      </div>

      <header className="release-title">
        <button type="button" className="button back-button" onClick={onBack}>← Back</button>
        <h1>{song.track}</h1>
        <p>by <a href={artistLastfmUrl(song)} target="_blank" rel="noreferrer">{song.artist}</a></p>
      </header>

      <div className="release-main">
        <nav className="track-nav" aria-label="Track navigation">
          <button type="button" className="button" onClick={() => onNavigate(order[(position - 1 + total) % total])}>Previous</button>
          <button type="button" className="button button-primary" onClick={() => onNavigate(order[(position + 1) % total])}>Next track</button>
          <span className="secondary">{position + 1} / {total}</span>
        </nav>
        <section>
          <h2 className="section-title">Lyrics</h2>
          <p className={song.lyrics ? 'lyrics' : 'secondary'}>{song.lyrics || 'Lyrics are not available for this track.'}</p>
        </section>
      </div>

      <section className="release-fans">
        <h2 className="section-title">Details</h2>
        <dl className="metadata">
          {song.album && <div><dt>Album</dt><dd>{song.album}</dd></div>}
          {song.listeners && <div><dt>Artist listeners</dt><dd>{formatCount(song.listeners)}</dd></div>}
          {song.playcount && <div><dt>Track plays</dt><dd>{formatCount(song.playcount)}</dd></div>}
        </dl>
        <TagSection title="codes" tags={themesOf(song)} empty="Not coded." />
        <TagSection title="clusters" tags={song.cluster ? [song.cluster] : []} empty="No single cluster." />
      </section>

      <aside className="release-artist" aria-label={`More by ${song.artist}`}>
        {moreTracks.length > 0 && (
          <div className="artist-tracks">
            <h2 className="section-title">More tracks</h2>
            <ul>
              {moreTracks.map(({ other, otherIndex }) => (
                <li key={otherIndex}><CoverLink song={other} index={otherIndex} meta={other.album} onNavigate={onNavigate} /></li>
              ))}
            </ul>
          </div>
        )}
      </aside>
    </article>
  )
}

export default App
