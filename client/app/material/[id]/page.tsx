'use client'

import DOMPurify from 'dompurify'
import katex from 'katex'
import { useState, useRef, useEffect, use } from 'react'
import Link from 'next/link'
import { usePathname, useRouter, useSearchParams } from 'next/navigation'
import { motion, AnimatePresence } from 'framer-motion'
import {
  ArrowLeft,
  FileText,
  Link as LinkIcon,
  Sparkles,
  MessageSquare,
  Brain,
  Loader2,
  Send,
  CheckCircle2,
  XCircle,
  ChevronRight,
  ChevronDown,
  SquarePen,
  Printer,
  MessageSquarePlus,
  Pencil,
  Trash2,
  Plus,
  Minus,
  PanelLeftClose,
  PanelLeft,
  MoreHorizontal,
  Mic,
  MicOff,
  X,
} from 'lucide-react'
import { Logo } from '@/components/logo'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { Label } from '@/components/ui/label'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Badge } from '@/components/ui/badge'
import { Slider } from '@/components/ui/slider'
import { RadioGroup, RadioGroupItem } from '@/components/ui/radio-group'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { toast } from 'sonner'
import { Separator } from '@/components/ui/separator'
import { UserDropdown } from '@/components/user-dropdown'
import { UsageStats } from '@/components/usage-stats'
import { useAuth } from '@/contexts/auth-context'
import {
  materialsAPI,
  tutorAPI,
  quizAPI,
  usageAPI,
  asrAPI,
  getWebSocketUrl,
  getApiToken,
  getOrCreateIdempotencyKey,
  clearIdempotencyKey,
} from '@/lib/api'
import type { Material, ChatMessage, QuizQuestion, QuizResult, ChatSession } from '@/lib/api'

function sanitizeMathHtml(html: string): string {
  return DOMPurify.sanitize(html, {
    ADD_TAGS: [
      'math', 'mrow', 'annotation', 'semantics', 'mtext', 'mn', 'mo', 'mi', 'mspace',
      'mover', 'munder', 'msup', 'msub', 'msubsup', 'mfrac', 'mroot', 'msqrt',
      'table', 'tr', 'td', 'th', 'tbody', 'thead', 'tfoot'
    ],
    ADD_ATTR: [
      'aria-hidden', 'encoding', 'xmlns', 'viewBox', 'd', 'fill', 'stroke',
      'stroke-width', 'mathvariant', 'display'
    ]
  })
}

function formatInlineMd(raw: string): string {
  if (!raw) return ''

  let processed = raw

  // 1. Process block math $$...$$
  processed = processed.replace(/\$\$([\s\S]+?)\$\$/g, (_, math) => {
    try {
      return katex.renderToString(math.trim(), { displayMode: true, throwOnError: false })
    } catch {
      return `$$${math}$$`
    }
  })

  // 2. Process inline math $...$
  processed = processed.replace(/\$([^\$\n]+?)\$/g, (_, math) => {
    try {
      return katex.renderToString(math.trim(), { displayMode: false, throwOnError: false })
    } catch {
      return `$${math}$`
    }
  })

  // 3. Process markdown formatting
  return processed
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/__(.*?)__/g, '<strong>$1</strong>')
    .replace(/\*((?!\*)[^*]+)\*/g, '<em>$1</em>')
    .replace(/_((?!_)[^_]+)_/g, '<em>$1</em>')
}

function renderMarkdown(text: string) {
  const lines = text.split('\n')
  const elements: React.ReactNode[] = []
  let key = 0
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]
    const leadingSpaces = line.match(/^\s*/)?.[0].length || 0
    const trimmed = line.trim()

    if (trimmed === '---' || trimmed === '***' || trimmed === '___') {
      elements.push(<hr key={key++} className="my-5 border-t border-border/50" />)
      continue
    }

    const headerMatch = trimmed.match(/^(#{1,4})\s*(.+)/)
    if (headerMatch) {
      const level = headerMatch[1].length
      const rawContent = headerMatch[2].trim()
      // Strip any surrounding ** or * the model adds around the header text
      const cleanedContent = rawContent.replace(/^\*{1,2}(.+?)\*{1,2}$/, '$1').trim()
      const htmlContent = sanitizeMathHtml(formatInlineMd(cleanedContent))
      if (level === 1) {
        elements.push(<h1 key={key++} className="font-bold text-xl mt-5 mb-2 text-foreground" dangerouslySetInnerHTML={{ __html: htmlContent }} />)
      } else if (level === 2) {
        elements.push(<h2 key={key++} className="font-bold text-lg mt-5 mb-2 text-foreground" dangerouslySetInnerHTML={{ __html: htmlContent }} />)
      } else if (level === 3) {
        elements.push(
          <h3 key={key++} className="font-bold text-lg mt-6 mb-2 text-primary border-b border-primary/10 pb-1.5" dangerouslySetInnerHTML={{ __html: htmlContent }} />
        )
      } else {
        elements.push(<h4 key={key++} className="font-semibold text-base mt-4 mb-2 text-foreground/90" dangerouslySetInnerHTML={{ __html: htmlContent }} />)
      }
    } else if (trimmed.startsWith('- ') || trimmed.startsWith('* ') || trimmed.startsWith('+ ')) {
      const indentClass = leadingSpaces >= 4 ? 'ml-8' : leadingSpaces >= 2 ? 'ml-6' : 'ml-4'
      const content = sanitizeMathHtml(formatInlineMd(trimmed.slice(2)))
      elements.push(<li key={key++} className={`${indentClass} list-disc leading-relaxed my-1 text-[15px]`} dangerouslySetInnerHTML={{ __html: content }} />)
    } else if (trimmed.match(/^\d+\.\s/)) {
      const indentClass = leadingSpaces >= 4 ? 'ml-8' : leadingSpaces >= 2 ? 'ml-6' : 'ml-4'
      const content = sanitizeMathHtml(formatInlineMd(trimmed.replace(/^\d+\.\s*(?:[•\-\–\—\+]\s*|\*(?!\*)\s*)?/, '')))
      elements.push(<li key={key++} className={`${indentClass} list-decimal leading-relaxed my-1 text-[15px]`} dangerouslySetInnerHTML={{ __html: content }} />)
    } else if (trimmed === '') {
      elements.push(<div key={key++} className="h-2" />)
    } else {
      const content = sanitizeMathHtml(formatInlineMd(line))
      elements.push(<p key={key++} dir="auto" className="leading-relaxed my-1.5 text-[15px] text-foreground/90" dangerouslySetInnerHTML={{ __html: content }} />)
    }
  }
  return elements
}


function escapeHtml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#x27;')
}

function printAsPDF(title: string, contentHtml: string) {
  const safeTitle = escapeHtml(title)
  const htmlContent = `
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <title>${safeTitle}</title>
      <style>
        body { font-family: system-ui, -apple-system, sans-serif; padding: 60px 40px; color: #1a1a2e; line-height: 1.6; background: #ffffff; }
        h1 { font-size: 24px; margin-bottom: 8px; color: #0f172a; }
        .meta { color: #64748b; font-size: 14px; margin-bottom: 24px; }
        hr { border: none; border-top: 1px solid #e2e8f0; margin: 24px 0; }
        
        /* Chat Styles */
        .chat-msg { margin-bottom: 16px; padding: 12px 16px; border-radius: 12px; max-width: 90%; }
        .chat-user { background: #4f46e5; color: #ffffff; margin-left: auto; }
        .chat-ai { background: #f1f5f9; color: #1a1a2e; margin-right: auto; }
        .chat-role { font-weight: 700; font-size: 12px; margin-bottom: 4px; display: block; text-transform: uppercase; letter-spacing: 0.05em; }
        
        /* Quiz Styles */
        .stats { display: flex; gap: 16px; margin-bottom: 32px; }
        .stat { flex: 1; text-align: center; padding: 16px; border-radius: 12px; background: #f8fafc; border: 1px solid #e2e8f0; }
        .stat-value { font-size: 24px; font-weight: 700; color: #0f172a; }
        .stat-label { font-size: 12px; color: #64748b; margin-top: 4px; }
        .stat.success { background: #f0fdf4; border-color: #bbf7d0; }
        .stat.success .stat-value { color: #16a34a; }
        .stat.error { background: #fef2f2; border-color: #fecaca; }
        .stat.error .stat-value { color: #dc2626; }
        
        .question-card { margin-bottom: 20px; padding: 16px; border-radius: 12px; border: 1px solid #e2e8f0; }
        .question-card.correct { background: #f0fdf4; border-color: #bbf7d0; }
        .question-card.incorrect { background: #fef2f2; border-color: #fecaca; }
        .question-header { display: flex; align-items: center; gap: 8px; margin-bottom: 12px; }
        .q-badge { font-size: 10px; padding: 2px 8px; border-radius: 99px; background: #e2e8f0; color: #475569; font-weight: 600; }
        .q-text { font-weight: 600; color: #0f172a; margin: 0; }
        .option { padding: 4px 0; padding-left: 20px; color: #334155; }
        .result-text { margin-top: 12px; font-size: 14px; font-weight: 600; }
        .result-text.correct { color: #16a34a; }
        .result-text.incorrect { color: #dc2626; }
        
        /* Summary Styles */
        .summary-h2 { font-size: 20px; color: #4f46e5; margin-top: 32px; margin-bottom: 12px; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.025em; }
        .summary-h4 { font-size: 16px; color: #1e293b; margin-top: 16px; margin-bottom: 8px; font-weight: 700; }
        .summary-h4 span { color: #4f46e5; margin-right: 8px; }
        .summary-p { margin-bottom: 12px; color: #334155; font-size: 15px; }
        .summary-list-item { margin-left: 0; margin-bottom: 10px; color: #334155; padding-left: 20px; position: relative; font-size: 15px; }
        .summary-list-item::before { content: "•"; position: absolute; left: 0; color: #1a1a2e; font-weight: bold; }
        .summary-numbered-item { margin-left: 0; margin-bottom: 10px; color: #334155; font-size: 15px; }
        .topic-bold { font-weight: 700; color: #0f172a; }
        
        @media print { 
          @page { margin: 0; }
          body { padding: 0; margin: 0; }
          table.print-container { width: 100%; border: none; border-collapse: collapse; }
          thead.print-header { display: table-header-group; }
          tfoot.print-footer { display: table-footer-group; }
          .print-header-space { height: 2cm; }
          .print-footer-space { height: 2cm; }
          .stat, .question-card, .chat-msg { 
            -webkit-print-color-adjust: exact; 
            print-color-adjust: exact; 
            page-break-inside: avoid;
            break-inside: avoid;
          }
        }
      </style>
    </head>
    <body>
      <table class="print-container">
        <thead class="print-header"><tr><td><div class="print-header-space"></div></td></tr></thead>
        <tbody>
          <tr><td style="padding: 0 20mm;">
            <h1>${safeTitle}</h1>
            <div class="meta" style="margin-top: 10px;">Exported from Study Buddy on ${new Date().toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric' })}</div>
            ${contentHtml}
            <hr>
            <div class="meta" style="text-align: center;">Generated by Study Buddy - AI-Powered Learning</div>
          </td></tr>
        </tbody>
        <tfoot class="print-footer"><tr><td><div class="print-footer-space"></div></td></tr></tfoot>
      </table>
      <script>
        window.onload = () => {
          setTimeout(() => {
            window.print();
          }, 500);
        };
      </script>
    </body>
    </html>
  `;

  const iframe = document.createElement('iframe');
  iframe.style.position = 'fixed';
  iframe.style.right = '0';
  iframe.style.bottom = '0';
  iframe.style.width = '0';
  iframe.style.height = '0';
  iframe.style.border = '0';
  document.body.appendChild(iframe);

  const doc = iframe.contentWindow?.document;
  if (!doc) {
    toast.error('Failed to generate PDF');
    return;
  }
  
  doc.open();
  doc.write(htmlContent);
  doc.close();

  // Clean up iframe after print dialog finishes
  iframe.contentWindow?.addEventListener('afterprint', () => {
    if (document.body.contains(iframe)) {
      document.body.removeChild(iframe);
    }
  });
}

const sourceTypeConfig: Record<string, { icon: React.ElementType; label: string; color: string }> = {
  pdf: { icon: FileText, label: 'PDF', color: 'bg-blue-500/10 text-blue-600' },
  url: { icon: LinkIcon, label: 'Article', color: 'bg-green-500/10 text-green-600' },
  topic: { icon: SquarePen, label: 'Topic', color: 'bg-purple-500/10 text-purple-600' },
}

export default function MaterialDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params)
  const router = useRouter()
  const pathname = usePathname()
  const searchParams = useSearchParams()
  const { user, isLoading: isAuthLoading } = useAuth()

  useEffect(() => {
    if (!isAuthLoading && !user) {
      router.replace('/')
    }
  }, [user, isAuthLoading, router])

  const [material, setMaterial] = useState<Material | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [isRenaming, setIsRenaming] = useState(false)
  const [renameInput, setRenameInput] = useState('')
  const [isDeleteDialogOpen, setIsDeleteDialogOpen] = useState(false)
  const [isDeleting, setIsDeleting] = useState(false)
  const [isGeneratingSummary, setIsGeneratingSummary] = useState(false)
  const [isGeneratingQuiz, setIsGeneratingQuiz] = useState(false)


  useEffect(() => {
    if (id.startsWith('temp-')) {
      setIsLoading(false)
      return
    }
    const loadMaterial = async () => {
      // 1. Try cached_materials for instant display
      const stored = localStorage.getItem('cached_materials')
      if (stored) {
        try {
          const materials: Material[] = JSON.parse(stored)
          const found = materials.find((m) => m.id === id)
          if (found) setMaterial(found)
        } catch { }
      }
      // 2. Also fetch fresh data from API to get the real title/status
      try {
        const fresh = await materialsAPI.get(id)
        if (fresh) setMaterial(fresh)
      } catch {
        // API unavailable, localStorage version is fine
      }
      setIsLoading(false)
    }
    loadMaterial()
  }, [id])

  const handleRename = async () => {
    if (!renameInput.trim() || !material) return
    try {
      await materialsAPI.rename(material.id, renameInput.trim())
      setMaterial({ ...material, title: renameInput.trim() })
      const cached = localStorage.getItem('cached_materials')
      if (cached) {
        const materials: Material[] = JSON.parse(cached)
        const updated = materials.map((m) =>
          m.id === material.id ? { ...m, title: renameInput.trim() } : m
        )
        localStorage.setItem('cached_materials', JSON.stringify(updated))
      }
      toast.success('Material renamed!')
    } catch {
      toast.error('Failed to rename material')
    } finally {
      setIsRenaming(false)
      setRenameInput('')
    }
  }

  const handleDeleteMaterial = async () => {
    if (!material) return
    setIsDeleting(true)
    try {
      if (!material.id.startsWith('temp-') && !material.id.startsWith('topic-')) {
        await materialsAPI.delete(material.id)
      }
      const cached = localStorage.getItem('cached_materials')
      if (cached) {
        const materials: Material[] = JSON.parse(cached)
        localStorage.setItem('cached_materials', JSON.stringify(materials.filter((m) => m.id !== material.id)))
      }
      toast.success('Material deleted')
      router.push('/dashboard')
    } catch {
      toast.error('Failed to delete material')
    } finally {
      setIsDeleting(false)
      setIsDeleteDialogOpen(false)
    }
  }

  const sourceType = sourceTypeConfig[material?.source_type ?? 'pdf'] || sourceTypeConfig.pdf
  const SourceIcon = sourceType.icon
  const isTopic = material?.source_type === 'topic'
  const requestedTab = searchParams.get('tab')
  const normalizedRequestedTab =
    requestedTab === 'summary' || requestedTab === 'chat' || requestedTab === 'quiz'
      ? requestedTab
      : null
  const resolvedTab = normalizedRequestedTab ?? 'summary'

  const handleTabChange = (value: string) => {
    if (value === resolvedTab) return
    router.replace(`${pathname}?tab=${value}`, { scroll: false })
  }

  useEffect(() => {
    if (!pathname) return
    if (requestedTab === resolvedTab) return
    router.replace(`${pathname}?tab=${resolvedTab}`, { scroll: false })
  }, [pathname, requestedTab, resolvedTab, router])

  if (isAuthLoading || !user) {
    return (
      <div className="min-h-screen bg-background flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-primary" />
      </div>
    )
  }

  if (isLoading && !material) {
    return (
      <div className="min-h-screen bg-background flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
      </div>
    )
  }

  if (!material) {
    return (
      <div className="min-h-screen bg-background flex items-center justify-center">
        <div className="text-center">
          <h2 className="text-xl font-semibold text-foreground mb-2">Material not found</h2>
          <Button onClick={() => router.push('/dashboard')}>
            <ArrowLeft className="mr-2 h-4 w-4" />
            Back to Dashboard
          </Button>
        </div>
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-background">
      <nav className="border-b border-border/50 bg-card/80 backdrop-blur-sm sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex justify-between items-center h-16">
            <Link href="/dashboard" className="flex items-center gap-2">
              <Logo />
            </Link>
            <div className="flex items-center gap-3">
              <UsageStats />
              <UserDropdown />
            </div>
          </div>
        </div>
      </nav>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="mb-6">
          <Button
            variant="ghost"
            size="sm"
            onClick={() => router.push('/dashboard')}
            className="mb-4 -ml-2"
          >
            <ArrowLeft className="mr-2 h-4 w-4" />
            Back to Materials
          </Button>

          <div className="flex items-start gap-4">
            <div className={`p-3 rounded-xl ${sourceType.color}`}>
              <SourceIcon className="w-6 h-6" />
            </div>
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2">
                {isRenaming ? (
                  <div className="flex items-center gap-2">
                    <Input
                      value={renameInput}
                      onChange={(e) => setRenameInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') handleRename()
                        if (e.key === 'Escape') { setIsRenaming(false); setRenameInput('') }
                      }}
                      maxLength={200}
                      className="text-xl font-bold h-10 w-64"
                      autoFocus
                    />
                    <Button size="sm" onClick={handleRename} disabled={!renameInput.trim()}>
                      Save
                    </Button>
                    <Button size="sm" variant="ghost" onClick={() => { setIsRenaming(false); setRenameInput('') }}>
                      Cancel
                    </Button>
                  </div>
                ) : (
                  <>
                    <h1 className="text-2xl sm:text-3xl font-bold text-foreground truncate">
                      {material.title}
                    </h1>
                    {!isTopic && (
                      <button
                        onClick={() => { setIsRenaming(true); setRenameInput(material.title) }}
                        className="p-1.5 rounded-lg hover:bg-muted transition-colors flex-shrink-0"
                        title="Rename"
                      >
                        <Pencil className="w-4 h-4 text-muted-foreground hover:text-foreground" />
                      </button>
                    )}
                    <button
                      onClick={() => setIsDeleteDialogOpen(true)}
                      className="p-1.5 rounded-lg hover:bg-destructive/10 transition-colors flex-shrink-0"
                      title="Delete"
                    >
                      <Trash2 className="w-4 h-4 text-muted-foreground hover:text-destructive" />
                    </button>
                  </>
                )}
              </div>
              <div className="flex items-center gap-2 mt-2">
                <Badge variant="secondary" className={sourceType.color}>
                  {sourceType.label}
                </Badge>
                <span className="text-sm text-muted-foreground">
                  Added {new Date(material.created_at).toLocaleDateString()}
                </span>
              </div>
            </div>
          </div>
        </div>

        <Tabs value={resolvedTab} onValueChange={handleTabChange} className="mt-6">
          <div className="flex justify-center mb-6">
            <TabsList className="grid w-full max-w-lg grid-cols-3 h-12 p-1.5 bg-muted/60 dark:bg-card/70 backdrop-blur-sm border border-border/80 dark:border-border/60 rounded-xl shadow-xs">
              <TabsTrigger
                value="summary"
                className="gap-2.5 text-[15px] sm:text-base font-semibold transition-all duration-200 cursor-pointer text-muted-foreground hover:text-primary hover:bg-primary/10 dark:hover:text-primary dark:hover:bg-primary/15 data-[state=active]:bg-card dark:data-[state=active]:bg-card/90 data-[state=active]:text-foreground data-[state=active]:shadow-xs"
              >
                <Sparkles className="h-4.5 w-4.5" />
                <span className="hidden sm:inline">Summary</span>
              </TabsTrigger>
              <TabsTrigger
                value="chat"
                className="gap-2.5 text-[15px] sm:text-base font-semibold transition-all duration-200 cursor-pointer text-muted-foreground hover:text-primary hover:bg-primary/10 dark:hover:text-primary dark:hover:bg-primary/15 data-[state=active]:bg-card dark:data-[state=active]:bg-card/90 data-[state=active]:text-foreground data-[state=active]:shadow-xs"
              >
                <MessageSquare className="h-4.5 w-4.5" />
                <span className="hidden sm:inline">Chat</span>
              </TabsTrigger>
              <TabsTrigger
                value="quiz"
                className="gap-2.5 text-[15px] sm:text-base font-semibold transition-all duration-200 cursor-pointer text-muted-foreground hover:text-primary hover:bg-primary/10 dark:hover:text-primary dark:hover:bg-primary/15 data-[state=active]:bg-card dark:data-[state=active]:bg-card/90 data-[state=active]:text-foreground data-[state=active]:shadow-xs"
              >
                <Brain className="h-4.5 w-4.5" />
                <span className="hidden sm:inline">Quiz</span>
              </TabsTrigger>
            </TabsList>
          </div>

          <TabsContent value="summary" forceMount className="mt-2">
            <SummaryTab
              materialId={id}
              sourceType={material.source_type}
              materialTitle={material.title}
              isGenerating={isGeneratingSummary}
              setIsGenerating={setIsGeneratingSummary}
              onTabChange={handleTabChange}
            />
          </TabsContent>

          <TabsContent value="chat" forceMount className="mt-6">
            <ChatTab materialId={id} sourceType={material.source_type} topic={material.topic} materialTitle={material.title} />
          </TabsContent>

          <TabsContent value="quiz" forceMount className="mt-6">
            <QuizTab
              materialId={id}
              sourceType={material.source_type}
              topic={material.topic}
              materialTitle={material.title}
              isGenerating={isGeneratingQuiz}
              setIsGenerating={setIsGeneratingQuiz}
            />
          </TabsContent>
        </Tabs>
      </main>

      <AlertDialog open={isDeleteDialogOpen} onOpenChange={setIsDeleteDialogOpen}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete Material</AlertDialogTitle>
            <AlertDialogDescription>
              Are you sure you want to delete this material? All associated chats, summaries, and quizzes will be permanently removed. This action cannot be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={isDeleting}>Cancel</AlertDialogCancel>
            <AlertDialogAction
              className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
              onClick={(e) => {
                e.preventDefault()
                handleDeleteMaterial()
              }}
              disabled={isDeleting}
            >
              {isDeleting ? (
                <>
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                  Deleting...
                </>
              ) : (
                'Delete'
              )}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}

function SummaryTab({ materialId, sourceType, materialTitle, isGenerating, setIsGenerating, onTabChange }: {
  materialId: string
  sourceType: string
  materialTitle: string
  isGenerating: boolean
  setIsGenerating: (v: boolean) => void
  onTabChange: (value: string) => void
}) {
  const [summary, setSummary] = useState<string | null>(null)
  const [isLoadingExisting, setIsLoadingExisting] = useState(true)
  const { updateUser } = useAuth()

  const refreshUsage = async () => {
    try {
      const data = await usageAPI.getUsage()
      updateUser({ usage: data })
      localStorage.setItem('usage_cache', JSON.stringify(data))
    } catch (err) {
      console.error('Failed to refresh usage:', err)
    }
  }

  const pollingRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const isMounted = useRef(true)

  useEffect(() => {
    isMounted.current = true
    return () => { isMounted.current = false }
  }, [])

  const startSummaryPoller = () => {
    if (pollingRef.current) return
    pollingRef.current = setInterval(async () => {
      try {
        const result = await materialsAPI.getSummary(materialId)
        if (result.summary && isMounted.current) {
          setSummary(result.summary)
          setIsLoadingExisting(false)
          setIsGenerating(false)
          localStorage.removeItem(`generating_summary_${materialId}`)
          clearInterval(pollingRef.current!)
          pollingRef.current = null
          refreshUsage()
        }
      } catch { }
    }, 4000)
  }

  useEffect(() => {
    const checkStatus = async () => {
      // 1. Check if we should be generating (from localStorage)
      const wasGenerating = localStorage.getItem(`generating_summary_${materialId}`) === 'true'
      if (wasGenerating) {
        setIsGenerating(true)
        startSummaryPoller()
      }

      // 2. Load existing summary
      try {
        const result = await materialsAPI.getSummary(materialId)
        if (result.summary) {
          setSummary(result.summary)
          if (wasGenerating) {
            setIsGenerating(false)
            localStorage.removeItem(`generating_summary_${materialId}`)
            if (pollingRef.current) {
              clearInterval(pollingRef.current)
              pollingRef.current = null
            }
          }
        }
      } catch {
        // no existing summary
      } finally {
        if (isMounted.current) setIsLoadingExisting(false)
      }
    }
    checkStatus()

    return () => {
      if (pollingRef.current) clearInterval(pollingRef.current)
    }
  }, [materialId, sourceType])

  const isSummarizingRef = useRef(false)

  const generateSummary = async () => {
    if (isSummarizingRef.current) return
    isSummarizingRef.current = true
    const idemScope = `summarize:${materialId}`
    const idemKey = getOrCreateIdempotencyKey(idemScope)

    setIsLoadingExisting(false)
    setIsGenerating(true)
    localStorage.setItem(`generating_summary_${materialId}`, 'true')
    startSummaryPoller() // Start polling in case we navigate away and back

    try {
      const result = await materialsAPI.summarize(materialId, idemKey)
      clearIdempotencyKey(idemScope)
      if (isMounted.current) {
        setSummary(result.summary)
        setIsLoadingExisting(false)
        toast.success('Summary generated!')
        refreshUsage()
      }
    } catch {
      toast.error('Failed to generate summary. Please try again.')
    } finally {
      isSummarizingRef.current = false
      if (isMounted.current) {
        setIsGenerating(false)
        localStorage.removeItem(`generating_summary_${materialId}`)
        if (pollingRef.current) {
          clearInterval(pollingRef.current)
          pollingRef.current = null
        }
      }
    }
  }

  const handleExportPDF = () => {
    if (!summary) return
    let subIndex = 0
    const html = summary
      .split('\n')
      .map((p) => {
        const trimmed = p.trim()
        if (!trimmed) return ''

        // Headers
        const mainMatch = trimmed.match(/^\[{2,4}###\s*(.+?)\s*###\]{2,4}$/)
        const subMatch = trimmed.match(/^\[{2,4}>>>\s*(.+?)\s*<<<\]{2,4}$/)

        if (mainMatch || trimmed.startsWith('###')) {
          const content = mainMatch ? mainMatch[1] : trimmed.replace(/^#+\s+/, '')
          return `<h2 class="summary-h2">${content}</h2>`
        }
        if (subMatch || trimmed.startsWith('####')) {
          subIndex++
          const content = subMatch ? subMatch[1] : trimmed.replace(/^#+\s+/, '')
          const hasNumbering = /^\d+[\.\-]/.test(content)
          return `<h4 class="summary-h4">${hasNumbering ? content : `${subIndex}. ${content}`}</h4>`
        }
        if (trimmed.startsWith('**') && trimmed.endsWith('**')) {
          return `<h2 class="summary-h2">${trimmed.replace(/\*\*/g, '')}</h2>`
        }

        // Convert numbered lists to bulleted lists to avoid double numbering with subheaders
        if (trimmed.match(/^\d+\./)) {
          // Remove the number and any following bullets/spaces
          let content = trimmed.replace(/^\d+\.\s*(?:[•\-\–\—\+]\s*|\*(?!\*)\s*)?/, '')
          if (content.includes('**')) {
            content = content.replace(/\*\*(.*?)\*\*/g, '<span class="topic-bold">$1</span>')
          }
          return `<div class="summary-list-item">${content}</div>`
        }

        // List item with potential bold topic
        if (trimmed.startsWith('- ')) {
          let content = trimmed.slice(2)
          if (content.includes('**')) {
            content = content.replace(/\*\*(.*?)\*\*/g, '<span class="topic-bold">$1</span>')
          }
          return `<div class="summary-list-item">${content}</div>`
        }

        // Paragraph with potential bold
        let pContent = trimmed
        if (pContent.includes('**')) {
          pContent = pContent.replace(/\*\*(.*?)\*\*/g, '<span class="topic-bold">$1</span>')
        }
        return `<p class="summary-p">${pContent}</p>`
      })
      .join('')
    printAsPDF(`Summary - ${materialTitle}`, html)
  }

  if (isLoadingExisting && !summary && !isGenerating) {
    return (
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}>
        <Card className="text-center py-12">
          <CardContent>
            <Loader2 className="w-8 h-8 mx-auto animate-spin text-muted-foreground" />
          </CardContent>
        </Card>
      </motion.div>
    )
  }

  return (
    <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}>
      {isGenerating ? (
        <Card className="text-center py-16">
          <CardContent className="flex flex-col items-center gap-6">
            <div className="w-16 h-16 bg-primary/10 rounded-2xl flex items-center justify-center">
              <Loader2 className="w-8 h-8 text-primary animate-spin" />
            </div>
            <div className="flex flex-col gap-1">
              <span className="text-xl font-semibold text-foreground">Generating your summary</span>
              <span className="text-muted-foreground">This will take just a few seconds...</span>
            </div>
          </CardContent>
        </Card>
      ) : !summary ? (
        <Card className="text-center py-12">
          <CardContent>
            <div className="w-16 h-16 mx-auto bg-primary/10 rounded-2xl flex items-center justify-center mb-6">
              <Sparkles className="w-8 h-8 text-primary" />
            </div>
            <h3 className="text-xl font-semibold text-foreground mb-2">Generate AI Summary</h3>
            <p className="text-muted-foreground mb-6 max-w-md mx-auto">
              Let AI analyze your material and create a comprehensive summary with key points and insights.
            </p>
            <Button onClick={generateSummary} disabled={isGenerating} size="lg">
              <Sparkles className="mr-2 h-4 w-4" />Generate Summary
            </Button>
          </CardContent>
        </Card>
      ) : (
        <Card>
          <CardHeader className="flex flex-row items-center justify-between">
            <div>
              <CardTitle>AI-Generated Summary</CardTitle>
              <CardDescription>Key points and insights from your material</CardDescription>
            </div>
            <Button variant="outline" size="sm" onClick={handleExportPDF}>
              <Printer className="mr-2 h-4 w-4" />
              Export PDF
            </Button>
          </CardHeader>
          <CardContent>
            <div className="space-y-8">
              {(() => {
                const lines = summary.split('\n')
                const sections: { title: string; level: number; content: string[] }[] = []
                let currentSection: { title: string; level: number; content: string[] } | null = null

                let lastHeader = ''
                lines.forEach(line => {
                  const trimmed = line.trim()
                  if (!trimmed) return

                  // Parse new unique markers
                  const mainHeaderMatch = trimmed.match(/^\[{2,4}###\s*(.+?)\s*###\]{2,4}$/)
                  const subHeaderMatch = trimmed.match(/^\[{2,4}>>>\s*(.+?)\s*<<<\]{2,4}$/)

                  // Legacy/Fallback matches
                  const legacyHeaderMatch = line.match(/^(#{3,4})\s+(.+)/)
                  const boldHeaderMatch = trimmed.startsWith('**') && trimmed.endsWith('**') && trimmed.length < 100
                  const numberedHeaderMatch = trimmed.match(/^\d+\s+(.+)/)

                  if (mainHeaderMatch || subHeaderMatch || legacyHeaderMatch || boldHeaderMatch || numberedHeaderMatch) {
                    const level = mainHeaderMatch ? 3 : (subHeaderMatch ? 4 : (legacyHeaderMatch ? legacyHeaderMatch[1].length : 3))
                    const title = mainHeaderMatch
                      ? mainHeaderMatch[1].trim()
                      : subHeaderMatch
                        ? subHeaderMatch[1].trim()
                        : legacyHeaderMatch
                          ? legacyHeaderMatch[2].replace(/\*+/g, '').trim()
                          : boldHeaderMatch
                            ? trimmed.replace(/\*\*/g, '').trim()
                            : numberedHeaderMatch
                              ? numberedHeaderMatch[1].trim()
                              : trimmed
                    const normalized = title.toLowerCase()
                    if (normalized && normalized === lastHeader) {
                      return
                    }
                    lastHeader = normalized
                    currentSection = { title, level, content: [] }
                    sections.push(currentSection)
                  } else if (currentSection) {
                    currentSection.content.push(line)
                  } else if (sections.length === 0) {
                    // Handle text before any header
                    currentSection = { title: 'Overview', level: 3, content: [line] }
                    sections.push(currentSection)
                  } else {
                    sections[sections.length - 1].content.push(line)
                  }
                })

                let subHeaderIndex = 0
                return sections.map((section, idx) => {
                  const titleLower = section.title.toLowerCase()
                  const isMajor = section.level === 3 || titleLower.includes('summary') || titleLower.includes('overview')
                  const tightenWidth = titleLower.includes('takeaway') || titleLower.includes('key topic')

                  if (isMajor) {
                    return (
                      <div key={idx} className="py-6">
                        {/* Centered Header with Lines */}
                        <div className="flex items-center gap-4 mb-8">
                          <div className="h-px flex-1 bg-gradient-to-r from-transparent to-primary/50" />
                          <h3 className="text-2xl font-bold text-primary px-4 whitespace-nowrap tracking-wide uppercase">
                            {section.title}
                          </h3>
                          <div className="h-px flex-1 bg-gradient-to-l from-transparent to-primary/50" />
                        </div>

                        <div className={`space-y-4 ${tightenWidth ? 'max-w-2xl' : 'max-w-3xl'} mx-auto px-4`}>
                          {section.content.map((line, lIdx) => (
                            <p
                              dir="auto"
                              key={lIdx}
                              className={`text-[19.5px] text-foreground leading-relaxed ${tightenWidth ? 'text-left' : 'text-center'}`}
                              dangerouslySetInnerHTML={{ __html: sanitizeMathHtml(formatInlineMd(line)) }}
                            />
                          ))}
                        </div>
                      </div>
                    )
                  }

                  // Sub-header as Collapsible Box (Accordion Style)
                  subHeaderIndex++
                  return (
                    <div key={idx} className="max-w-4xl mx-auto px-4 mb-4">
                      <Collapsible className="group">
                        <CollapsibleTrigger className="flex w-full items-center justify-between p-4 rounded-xl border border-border bg-card/50 hover:bg-muted/50 transition-all text-left shadow-sm">
                          <div className="flex items-center gap-3">
                            <div className="flex items-center justify-center w-6 h-6 rounded-lg bg-primary/10 text-primary group-data-[state=open]:rotate-180 transition-transform">
                              <ChevronDown className="h-4 w-4" />
                            </div>
                            <span className="text-lg font-bold text-foreground">{subHeaderIndex}. {section.title}</span>
                          </div>
                        </CollapsibleTrigger>
                        <CollapsibleContent className="px-6 py-4 space-y-4 border-x border-b rounded-b-xl bg-card/30">
                          {section.content.map((line, lIdx) => {
                            const tLine = line.trim()
                            if (tLine.startsWith('- ')) {
                              const content = tLine.replace(/^- /, '')
                              return (
                                <div key={lIdx} className="flex gap-3 items-start text-lg text-foreground leading-relaxed">
                                  <div className="w-1.5 h-1.5 rounded-full bg-primary/40 mt-2 flex-shrink-0" />
                                  <span dangerouslySetInnerHTML={{ __html: sanitizeMathHtml(formatInlineMd(content)) }} />
                                </div>
                              )
                            }
                            return (
                              <p
                                dir="auto"
                                key={lIdx}
                                className="text-lg text-foreground leading-relaxed"
                                dangerouslySetInnerHTML={{ __html: sanitizeMathHtml(formatInlineMd(line)) }}
                              />
                            )
                          })}
                        </CollapsibleContent>
                      </Collapsible>
                    </div>
                  )
                })
              })()}
            </div>
          </CardContent>
        </Card>
      )}
    </motion.div>
  )
}

function classifyQueryIntentOptimistic(query: string): 'simple' | 'complex' | 'chitchat' | 'unsafe' | null {
  const q = query.trim().toLowerCase()
  if (!q) return null

  // Chitchat fast check (matching backend regex/patterns)
  const chitchatRegex = /^\s*(hi|hey|hello|yo|thanks?|thank you|ok|okay|bye|good (morning|afternoon|evening|night|day)|مرحبا|أ?اهلا|السلام عليكم|شكرا|تمام|باي|مع السلامة)[\s.,!؟?~:;()\-]*$/i
  if (q.length < 2 || chitchatRegex.test(q)) {
    return 'chitchat'
  }

  // Unsafe / gibberish fast check
  const keyboardRows = ['asdf', 'qwer', 'zxcv', 'hjkl', 'sdfg', 'dfgh', 'qazwsx']
  for (const row of keyboardRows) {
    if (q.includes(row)) return 'unsafe'
  }
  if (/(.)\1{4,}/.test(q)) {
    return 'unsafe'
  }

  // Complex query heuristics (multi-part, comparisons, derivations, etc.)
  const hasMultipleQuestions = (query.match(/\?|؟/g) || []).length > 1
  const hasComparison = /\b(compare|contrast|difference between|versus|\bvs\b|\bvs\.\b|pros and cons|advantages and disadvantages|trade-offs?|tradeoffs?)\b/i.test(query)
  const hasMultiPart = /\b(and also|explain both|in addition to|as well as|firstly.*secondly|step-by-step|step by step)\b/i.test(query)
  const isDetailedQuery = query.split(/\s+/).length > 35

  if (hasMultipleQuestions || hasComparison || hasMultiPart || isDetailedQuery) {
    return 'complex'
  }

  return 'simple'
}

function ChatTab({ materialId, sourceType, topic, materialTitle }: {
  materialId: string
  sourceType: string
  topic?: string
  materialTitle: string
}) {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [sessions, setSessions] = useState<ChatSession[]>([])
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null)
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [isStreaming, setIsStreaming] = useState(false)
  const [wsFallback, setWsFallback] = useState(false)
  const [currentQueryIntent, setCurrentQueryIntent] = useState<'simple' | 'complex' | 'chitchat' | 'unsafe' | null>(null)
  const [isSessionsLoading, setIsSessionsLoading] = useState(true)
  const [isCreatingSession, setIsCreatingSession] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [renamingSessionId, setRenamingSessionId] = useState<string | null>(null)
  const [renameSessionInput, setRenameSessionInput] = useState('')
  const [asrLang, setAsrLang] = useState<'en' | 'ar'>('en')
  const [isRecording, setIsRecording] = useState(false)
  const [isTranscribing, setIsTranscribing] = useState(false)
  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const audioChunksRef = useRef<Blob[]>([])
  const isDiscardedRef = useRef(false)
  const scrollRef = useRef<HTMLDivElement>(null)
  const lastUserMessageRef = useRef<HTMLDivElement | null>(null)
  const shouldScrollToUserRef = useRef(false)
  const pollingRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const sessionSocketsRef = useRef<Map<string, WebSocket>>(new Map())
  const isMounted = useRef(true)

  const currentSessionIdRef = useRef<string | null>(null)
  currentSessionIdRef.current = currentSessionId

  // Track in-flight streaming responses per session so switching back restores live stream state
  const activeStreamsRef = useRef<Map<string, {
    userMessage?: ChatMessage
    content: string
    isStreaming: boolean
    intent: 'simple' | 'complex' | 'chitchat' | 'unsafe' | null
  }>>(new Map())

  useEffect(() => {
    isMounted.current = true
    return () => {
      isMounted.current = false
      sessionSocketsRef.current.forEach((ws) => {
        try { ws.close() } catch {}
      })
      sessionSocketsRef.current.clear()
    }
  }, [])

  const getOrConnectSessionWebSocket = async (sessionId: string): Promise<WebSocket> => {
    const existing = sessionSocketsRef.current.get(sessionId)
    if (existing && existing.readyState === WebSocket.OPEN) {
      return existing
    }
    if (existing) {
      try { existing.close() } catch {}
      sessionSocketsRef.current.delete(sessionId)
    }

    const token = getApiToken()
    const url = getWebSocketUrl('/ws/chat')

    return new Promise((resolve, reject) => {
      const ws = new WebSocket(url)
      let authTimeout: ReturnType<typeof setTimeout> | null = setTimeout(() => {
        try { ws.close() } catch {}
        reject(new Error('Auth handshake timeout'))
      }, 8000)

      ws.onopen = () => {
        ws.send(JSON.stringify({ type: 'auth', token }))
      }

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data)
          if (data.type === 'auth_ok') {
            if (authTimeout) clearTimeout(authTimeout)
            authTimeout = null
            sessionSocketsRef.current.set(sessionId, ws)
            resolve(ws)
          }
        } catch {
          if (authTimeout) clearTimeout(authTimeout)
          reject(new Error('Invalid handshake response'))
        }
      }

      ws.onerror = (err) => {
        if (authTimeout) clearTimeout(authTimeout)
        reject(err)
      }

      ws.onclose = () => {
        if (authTimeout) clearTimeout(authTimeout)
        if (sessionSocketsRef.current.get(sessionId) === ws) {
          sessionSocketsRef.current.delete(sessionId)
        }
      }
    })
  }

  const startChatPoller = (sid: string) => {
    if (pollingRef.current) return
    pollingRef.current = setInterval(async () => {
      try {
        const data = await tutorAPI.getSessionMessages(sid)
        const formatted: ChatMessage[] = data.map((m: any) => ({
          id: m.id || Math.random().toString(),
          role: m.role as 'user' | 'assistant',
          content: m.content,
          timestamp: m.created_at || new Date().toISOString()
        }))

        // If the last message is from assistant, we are done
        if (formatted.length > 0 && formatted[formatted.length - 1].role === 'assistant') {
          if (isMounted.current && currentSessionIdRef.current === sid) {
            setMessages(formatted)
            setIsLoading(false)
            setIsStreaming(false)
            setCurrentQueryIntent(null)
          }
          localStorage.removeItem(`waiting_chat_${sid}`)
          activeStreamsRef.current.delete(sid)
          if (pollingRef.current) {
            clearInterval(pollingRef.current)
            pollingRef.current = null
          }
        }
      } catch { }
    }, 2500)
  }

  const isInitializingRef = useRef(false)

  useEffect(() => {
    const loadSessions = async () => {
      if (isInitializingRef.current) return
      isInitializingRef.current = true
      
      try {
        const data = await tutorAPI.listSessions(materialId)
        if (isMounted.current) setSessions(data)
        
        if (data.length > 0) {
          if (isMounted.current) setCurrentSessionId(data[0].id)
        } else {
          const initScope = `init_session:${materialId}`
          const initKey = getOrCreateIdempotencyKey(initScope)
          try {
            const newSession = await tutorAPI.createSession(materialId, 'Untitled Chat', initKey)
            clearIdempotencyKey(initScope)
            if (isMounted.current) {
              setSessions([newSession])
              setCurrentSessionId(newSession.id)
              setMessages([])
            }
          } catch (createErr) {
            console.error('Failed to auto-create session', createErr)
          }
        }
      } catch (err) {
        console.error('Failed to load sessions', err)
      } finally {
        if (isMounted.current) setIsSessionsLoading(false)
        isInitializingRef.current = false
      }
    }
    loadSessions()
  }, [materialId])

  useEffect(() => {
    if (currentSessionId) {
      const sid = currentSessionId!

      // Check if this session is currently actively streaming
      const activeStream = activeStreamsRef.current.get(sid)
      if (activeStream && activeStream.isStreaming) {
        setIsLoading(true)
        setIsStreaming(true)
        setCurrentQueryIntent(activeStream.intent)

        // Immediately populate messages with user question and streaming assistant placeholder
        // so switching between active chats never blanks the question
        const initialMsgs: ChatMessage[] = []
        if (activeStream.userMessage) {
          initialMsgs.push(activeStream.userMessage)
        }
        initialMsgs.push({
          id: `streaming-${sid}`,
          role: 'assistant',
          content: activeStream.content,
          timestamp: new Date().toISOString(),
        })
        setMessages(initialMsgs)
      } else {
        const wasWaiting = localStorage.getItem(`waiting_chat_${sid}`) === 'true'
        if (wasWaiting) {
          setIsLoading(true)
          setIsStreaming(false)
          startChatPoller(sid)
        } else {
          setIsLoading(false)
          setIsStreaming(false)
          setCurrentQueryIntent(null)
        }
      }

      const loadMessages = async () => {
        try {
          const data = await tutorAPI.getSessionMessages(sid)
          const formatted: ChatMessage[] = data.map((m: any) => ({
            id: m.id || Math.random().toString(),
            role: m.role as 'user' | 'assistant',
            content: m.content,
            timestamp: m.created_at || new Date().toISOString()
          }))

          if (isMounted.current && currentSessionIdRef.current === sid) {
            const currentActive = activeStreamsRef.current.get(sid)
            if (currentActive && currentActive.isStreaming) {
              // Ensure user message is not lost even if DB has not persisted it yet
              if (currentActive.userMessage && !formatted.some(m => m.role === 'user' && m.content === currentActive.userMessage?.content)) {
                formatted.push(currentActive.userMessage)
              }

              // If the DB does not yet have the assistant message, preserve the live in-flight streaming message
              if (formatted.length === 0 || formatted[formatted.length - 1].role !== 'assistant') {
                formatted.push({
                  id: `streaming-${sid}`,
                  role: 'assistant',
                  content: currentActive.content,
                  timestamp: new Date().toISOString(),
                })
              }
              setMessages(formatted)
              setIsLoading(true)
              setIsStreaming(true)
              setCurrentQueryIntent(currentActive.intent)
            } else {
              setMessages(formatted)
              const wasWaiting = localStorage.getItem(`waiting_chat_${sid}`) === 'true'
              if (wasWaiting) {
                if (formatted.length === 0 || formatted[formatted.length - 1].role === 'assistant') {
                  setIsLoading(false)
                  localStorage.removeItem(`waiting_chat_${sid}`)
                  if (pollingRef.current) {
                    clearInterval(pollingRef.current)
                    pollingRef.current = null
                  }
                }
              }
            }
          }
        } catch (err) {
          console.error('Failed to load messages', err)
          if (isMounted.current && currentSessionIdRef.current === sid) {
            const currentActive = activeStreamsRef.current.get(sid)
            if (!currentActive?.isStreaming) {
              setIsLoading(false)
            }
          }
        }
      }
      loadMessages()
    } else {
      setMessages([])
      setIsLoading(false)
      setIsStreaming(false)
      setCurrentQueryIntent(null)
    }

    return () => {
      if (pollingRef.current) {
        clearInterval(pollingRef.current)
        pollingRef.current = null
      }
    }
  }, [currentSessionId])

  const scrollToLastUser = () => {
    if (lastUserMessageRef.current) {
      lastUserMessageRef.current.scrollIntoView({ block: 'start', behavior: 'auto' })
    }
  }

  useEffect(() => {
    if (shouldScrollToUserRef.current) {
      scrollToLastUser()
      shouldScrollToUserRef.current = false
    }
  }, [messages])

  const isCreatingSessionRef = useRef(false)

  const createNewSession = async () => {
    if (isCreatingSessionRef.current) return
    isCreatingSessionRef.current = true
    const idemScope = `create_session:${materialId}`
    const idemKey = getOrCreateIdempotencyKey(idemScope)

    setIsCreatingSession(true)
    try {
      const newSession = await tutorAPI.createSession(materialId, 'Untitled Chat', idemKey)
      clearIdempotencyKey(idemScope)
      setSessions([...sessions, newSession])
      setCurrentSessionId(newSession.id)
      setMessages([])
      setIsLoading(false)
      setIsStreaming(false)
      setCurrentQueryIntent(null)
    } catch (err) {
      toast.error('Failed to create new session')
    } finally {
      isCreatingSessionRef.current = false
      setIsCreatingSession(false)
    }
  }

  const deleteSession = async (sid: string, e: React.MouseEvent) => {
    e.stopPropagation()
    try {
      const ws = sessionSocketsRef.current.get(sid)
      if (ws) {
        try { ws.close() } catch {}
        sessionSocketsRef.current.delete(sid)
      }
      activeStreamsRef.current.delete(sid)
      await tutorAPI.deleteSession(sid)
      const updated = sessions.filter(s => s.id !== sid)
      setSessions(updated)
      if (currentSessionId === sid) {
        setCurrentSessionId(updated.length > 0 ? updated[0].id : null)
      }
      localStorage.removeItem(`waiting_chat_${sid}`)
      toast.success('Session deleted')
    } catch (err) {
      toast.error('Failed to delete session')
    }
  }

  const renameSession = async (sid: string, title: string) => {
    if (!title.trim()) return
    try {
      await tutorAPI.renameSession(sid, title.trim())
      setSessions(prev => prev.map(s => s.id === sid ? { ...s, title: title.trim() } : s))
      toast.success('Session renamed')
    } catch {
      toast.error('Failed to rename session')
    } finally {
      setRenamingSessionId(null)
      setRenameSessionInput('')
    }
  }

  const sendMessage = async () => {
    if (input.trim().length < 2 || isLoading) return

    let sessionId = currentSessionId
    if (!sessionId) {
      const initScope = `create_session:${materialId}`
      const initKey = getOrCreateIdempotencyKey(initScope)
      try {
        const newSession = await tutorAPI.createSession(materialId, 'Untitled Chat', initKey)
        clearIdempotencyKey(initScope)
        setSessions([newSession])
        setCurrentSessionId(newSession.id)
        sessionId = newSession.id
      } catch (err) {
        toast.error('Failed to initialize chat')
        return
      }
    }

    const currentInput = input.trim()
    setInput('')
    const userMsg: ChatMessage = {
      id: Date.now().toString(),
      role: 'user',
      content: currentInput,
      timestamp: new Date().toISOString(),
    }
    setMessages((prev) => [...prev, userMsg])
    setIsLoading(true)
    shouldScrollToUserRef.current = true

    const initialIntent = classifyQueryIntentOptimistic(currentInput)
    setCurrentQueryIntent(initialIntent)

    // Track active background streaming state per session
    activeStreamsRef.current.set(sessionId, {
      userMessage: userMsg,
      content: '',
      isStreaming: true,
      intent: initialIntent,
    })
    localStorage.setItem(`waiting_chat_${sessionId}`, 'true')

    // Attempt WebSocket connection for this specific session with exponential back-off retries
    let ws: WebSocket | null = null
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        ws = await getOrConnectSessionWebSocket(sessionId)
        if (ws && ws.readyState === WebSocket.OPEN) break
      } catch (err) {
        console.warn(`WebSocket connection attempt ${attempt + 1} failed for session ${sessionId}:`, err)
        if (attempt < 2) await new Promise((r) => setTimeout(r, 1000 * Math.pow(2, attempt)))
      }
    }

    if (ws && ws.readyState === WebSocket.OPEN) {
      setWsFallback(false)
      setIsStreaming(true)

      // Append initial assistant message for live streaming
      setMessages((prev) => [
        ...prev,
        { id: `streaming-${sessionId}`, role: 'assistant', content: '', timestamp: new Date().toISOString() },
      ])

      let watchdogTimer: ReturnType<typeof setTimeout> | null = setTimeout(() => {
        if (isMounted.current) {
          console.warn('Chat stream safety watchdog timeout triggered')
          activeStreamsRef.current.delete(sessionId)
          localStorage.removeItem(`waiting_chat_${sessionId}`)
          if (currentSessionIdRef.current === sessionId) {
            setIsStreaming(false)
            setIsLoading(false)
          }
        }
      }, 60000)

      const handleStreamComplete = () => {
        if (watchdogTimer) {
          clearTimeout(watchdogTimer)
          watchdogTimer = null
        }
        activeStreamsRef.current.delete(sessionId)
        localStorage.removeItem(`waiting_chat_${sessionId}`)

        if (isMounted.current && currentSessionIdRef.current === sessionId) {
          setIsStreaming(false)
          setIsLoading(false)
          setCurrentQueryIntent(null)
        }

        // Generate title if Untitled Chat even if the user switched to another session in the meantime
        if (isMounted.current) {
          const currentTitle = sessions.find((s) => s.id === sessionId)?.title
          if (!currentTitle || currentTitle === 'Untitled Chat') {
            tutorAPI
              .extractTitle(sessionId!, currentInput)
              .then((titleData) => {
                if (isMounted.current && titleData?.title) {
                  setSessions((prev) =>
                    prev.map((s) => (s.id === sessionId ? { ...s, title: titleData.title } : s))
                  )
                }
              })
              .catch(() => {})
          }
        }
      }

      ws.onmessage = (event) => {
        const chunk = event.data

        if (chunk === '[DONE]') {
          handleStreamComplete()
          return
        }

        try {
          const parsed = JSON.parse(chunk)
          // Double-check session isolation if session_id is present
          if (parsed.session_id && parsed.session_id !== sessionId) {
            return
          }
          if (parsed.type === 'done') {
            handleStreamComplete()
            return
          }
          if (parsed.type === 'intent') {
            const streamState = activeStreamsRef.current.get(sessionId)
            if (streamState) {
              streamState.intent = parsed.intent
            }
            if (isMounted.current && currentSessionIdRef.current === sessionId) {
              setCurrentQueryIntent(parsed.intent)
            }
            return
          }
          if (parsed.type === 'error') {
            if (watchdogTimer) {
              clearTimeout(watchdogTimer)
              watchdogTimer = null
            }
            activeStreamsRef.current.delete(sessionId)
            localStorage.removeItem(`waiting_chat_${sessionId}`)
            if (isMounted.current && currentSessionIdRef.current === sessionId) {
              toast.error(parsed.message || 'Error generating response')
              setIsStreaming(false)
              setIsLoading(false)
              setCurrentQueryIntent(null)
            }
            return
          }
        } catch {}

        // Accumulate chunk in active session buffer
        const streamState = activeStreamsRef.current.get(sessionId)
        if (streamState) {
          streamState.content += chunk
        }

        // Only update live message state if user is currently looking at this session
        if (isMounted.current && currentSessionIdRef.current === sessionId) {
          setMessages((prev) => {
            const currentContent = streamState ? streamState.content : chunk
            if (prev.length === 0) {
              return [{
                id: `streaming-${sessionId}`,
                role: 'assistant',
                content: currentContent,
                timestamp: new Date().toISOString(),
              }]
            }
            const lastIndex = prev.length - 1
            if (prev[lastIndex].role !== 'assistant') {
              return [
                ...prev,
                {
                  id: `streaming-${sessionId}`,
                  role: 'assistant',
                  content: currentContent,
                  timestamp: new Date().toISOString(),
                }
              ]
            }
            const updated = [...prev]
            updated[lastIndex] = {
              ...updated[lastIndex],
              content: currentContent,
            }
            return updated
          })
        }
      }

      ws.onerror = (err) => {
        console.error('WS error during streaming:', err)
        if (watchdogTimer) {
          clearTimeout(watchdogTimer)
          watchdogTimer = null
        }
        activeStreamsRef.current.delete(sessionId)
        localStorage.removeItem(`waiting_chat_${sessionId}`)
        if (isMounted.current && currentSessionIdRef.current === sessionId) {
          setIsStreaming(false)
          setIsLoading(false)
          setCurrentQueryIntent(null)
        }
      }

      ws.onclose = () => {
        if (watchdogTimer) {
          clearTimeout(watchdogTimer)
          watchdogTimer = null
        }
        activeStreamsRef.current.delete(sessionId)
        localStorage.removeItem(`waiting_chat_${sessionId}`)
        if (isMounted.current && currentSessionIdRef.current === sessionId) {
          setIsStreaming(false)
          setIsLoading(false)
          setCurrentQueryIntent(null)
        }
        if (sessionSocketsRef.current.get(sessionId) === ws) {
          sessionSocketsRef.current.delete(sessionId)
        }
      }

      ws.send(
        JSON.stringify({
          query: currentInput,
          material_id: materialId,
          session_id: sessionId,
          source_type: sourceType,
        })
      )
    } else {
      // Fall back to HTTP POST /api/tutor/ask if WS is unavailable
      setWsFallback(true)
      const askScope = `tutor_ask:${sessionId}:${currentInput}`
      const askKey = getOrCreateIdempotencyKey(askScope)
      try {
        const data = await tutorAPI.ask(currentInput, sourceType, materialId, sessionId!, askKey)
        clearIdempotencyKey(askScope)
        if (data.intent) {
          setCurrentQueryIntent(data.intent as any)
        }
        if (isMounted.current && currentSessionId === sessionId) {
          setMessages((prev) => [
            ...prev,
            { id: Date.now().toString(), role: 'assistant', content: data.answer, timestamp: new Date().toISOString() },
          ])

          if (sessions.find((s) => s.id === sessionId)?.title === 'Untitled Chat') {
            try {
              const titleData = await tutorAPI.extractTitle(sessionId!, currentInput)
              setSessions((prev) =>
                prev.map((s) => (s.id === sessionId ? { ...s, title: titleData.title } : s))
              )
            } catch {}
          }
        }
      } catch {
        if (isMounted.current) toast.error('Failed to get response')
      } finally {
        activeStreamsRef.current.delete(sessionId!)
        localStorage.removeItem(`waiting_chat_${sessionId}`)
        if (isMounted.current && currentSessionIdRef.current === sessionId) {
          setIsLoading(false)
          setCurrentQueryIntent(null)
        }
      }
    }
  }

  const handleExportPDF = () => {
    if (messages.length === 0) return
    const currentTitle = sessions.find(s => s.id === currentSessionId)?.title || 'Chat'
    const escapeHtml = (value: string) =>
      value
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')

    const formatInline = (value: string) =>
      escapeHtml(value).replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')

    const html = messages.map(m => {
      const lines = m.content.split('\n')
      const parts = lines.map((line) => {
        const trimmed = line.trim()
        if (!trimmed) return '<div style="height:6px"></div>'

        const headerMatch = trimmed.match(/^(#{1,4})\s*(.+)$/)
        if (headerMatch) {
          const level = headerMatch[1].length
          const text = formatInline(headerMatch[2])
          if (level === 1) return `<h2 style="margin:14px 0 6px;font-size:18px;font-weight:700;color:#0f172a;">${text}</h2>`
          if (level === 2) return `<h3 style="margin:12px 0 6px;font-size:16px;font-weight:700;color:#0f172a;">${text}</h3>`
          if (level === 3) return `<h3 style="margin:12px 0 6px;font-size:15px;font-weight:700;color:#4f46e5;border-bottom:1px solid #e2e8f0;padding-bottom:2px">${text}</h3>`
          return `<h4 style="margin:10px 0 4px;font-size:13px;font-weight:700;color:#334155;">${text}</h4>`
        }

        if (trimmed === '---' || trimmed === '***' || trimmed === '___') {
          return '<hr style="border:none;border-top:1px solid #e2e8f0;margin:20px 0"/>'
        }

        const bulletMatch = trimmed.match(/^[-*+]\s+(.*)$/)
        if (bulletMatch) {
          return `<div style="margin:4px 0 4px 16px;">• ${formatInline(bulletMatch[1])}</div>`
        }

        const numberMatch = trimmed.match(/^(\d+\.)\s+(.*)$/)
        if (numberMatch) {
          return `<div style="margin:4px 0 4px 16px;">${formatInline(numberMatch[1])} ${formatInline(numberMatch[2])}</div>`
        }

        return `<div style="margin:4px 0;">${formatInline(trimmed)}</div>`
      }).join('')

      return `
      <div class="chat-msg ${m.role === 'user' ? 'chat-user' : 'chat-ai'}">
        <span class="chat-role">${m.role}</span>
        <div>${parts}</div>
      </div>
    `}).join('')
    printAsPDF(`Chat Session - ${currentTitle}`, html)
  }

  return (
    <div className="h-[calc(100vh-9.5rem)] min-h-[870px] max-h-[880px] flex flex-col overflow-hidden border border-border/80 dark:border-border/60 shadow-sm bg-card rounded-2xl">
      {/* Header */}
      <div className="px-3 md:px-5 border-b border-border/80 dark:border-border/60 bg-muted/40 dark:bg-card/90 backdrop-blur-sm h-16 md:h-18 flex items-center justify-between shrink-0 group">
        <div className="flex items-center gap-2 md:gap-3 min-w-0 flex-1 mr-2">
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setSidebarOpen(!sidebarOpen)}
            className="h-9 w-9 p-0 flex flex-shrink-0 hover:bg-muted rounded-lg"
            title={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
          >
            {sidebarOpen ? <PanelLeftClose className="h-4 w-4" /> : <PanelLeft className="h-4 w-4" />}
          </Button>

          <Badge variant="secondary" className="bg-primary/10 text-primary text-[10px] h-5 flex-shrink-0 px-1.5 md:px-2 font-bold">LIVE</Badge>
          {wsFallback && (
            <Badge variant="outline" className="text-[10px] h-5 px-1.5 md:px-2 text-amber-500 border-amber-500/30 bg-amber-500/10 flex-shrink-0">
              ⚡ HTTP Fallback
            </Badge>
          )}

          {/* Session Picker Dropdown / Title */}
          <div className="flex items-center gap-1 min-w-0 flex-1">
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <button className="flex items-center gap-1 min-w-0 hover:bg-muted/60 px-2 py-1.5 rounded-lg transition-colors text-left max-w-full group/title">
                  <span className="text-sm md:text-base font-semibold truncate text-foreground">
                    {(sessions.find(s => s.id === currentSessionId)?.title || 'Untitled Chat').slice(0, 50)}
                  </span>
                  <ChevronDown className="h-3.5 w-3.5 text-muted-foreground group-hover/title:text-foreground shrink-0" />
                </button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="start" className="w-64 max-h-80 overflow-y-auto z-50">
                <div className="p-1">
                  <DropdownMenuItem
                    onClick={createNewSession}
                    disabled={isCreatingSession}
                    className="cursor-pointer font-medium text-primary flex items-center gap-2"
                  >
                    <Plus className="h-4 w-4" />
                    New Chat
                  </DropdownMenuItem>
                </div>
                <Separator className="my-1" />
                {isSessionsLoading ? (
                  <div className="flex justify-center py-3">
                    <Loader2 className="animate-spin h-4 w-4 text-muted-foreground" />
                  </div>
                ) : (
                  sessions.map((s) => (
                    <DropdownMenuItem
                      key={s.id}
                      onClick={() => {
                        setCurrentSessionId(s.id)
                        if (typeof window !== 'undefined' && window.innerWidth < 768) {
                          setSidebarOpen(false)
                        }
                      }}
                      className={`cursor-pointer flex items-center justify-between gap-2 py-2 ${s.id === currentSessionId ? 'font-semibold text-primary bg-primary/10' : ''}`}
                    >
                      <div className="flex items-center gap-2 min-w-0 flex-1">
                        <MessageSquare className="h-3.5 w-3.5 shrink-0" />
                        <span className="truncate text-xs md:text-sm">{s.title || 'Untitled Chat'}</span>
                      </div>
                    </DropdownMenuItem>
                  ))
                )}
              </DropdownMenuContent>
            </DropdownMenu>

            {currentSessionId && (
              <div className="flex items-center gap-0.5 shrink-0">
                <button
                  onClick={() => {
                    const s = sessions.find(s => s.id === currentSessionId)
                    if (s) { setRenamingSessionId(s.id); setRenameSessionInput(s.title) }
                  }}
                  className="p-1.5 rounded-lg hover:bg-muted transition-colors flex-shrink-0 opacity-100 md:opacity-0 md:group-hover:opacity-100"
                  title="Rename session"
                >
                  <Pencil className="w-3.5 h-3.5 text-muted-foreground hover:text-foreground" />
                </button>
                <button
                  onClick={(e) => deleteSession(currentSessionId, e as any)}
                  className="p-1.5 rounded-lg hover:bg-destructive/10 transition-colors flex-shrink-0 opacity-100 md:opacity-0 md:group-hover:opacity-100"
                  title="Delete session"
                >
                  <Trash2 className="w-3.5 h-3.5 text-muted-foreground hover:text-destructive" />
                </button>
              </div>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2 flex-shrink-0">
          <Button variant="ghost" size="sm" onClick={handleExportPDF} disabled={messages.length === 0} className="h-9 w-9 p-0 hover:bg-muted rounded-lg" title="Export as PDF">
            <Printer className="h-4.5 w-4.5" />
          </Button>
        </div>
      </div>

      {/* Body */}
      <div className="flex-1 flex overflow-hidden min-h-0 relative">
        {/* Mobile Backdrop Overlay */}
        {sidebarOpen && (
          <div
            onClick={() => setSidebarOpen(false)}
            className="fixed inset-0 bg-black/60 backdrop-blur-xs z-20 md:hidden transition-opacity"
          />
        )}

        {/* Sidebar (Desktop Side Panel + Mobile Drawer) */}
        {sidebarOpen && (
          <div className="absolute md:relative inset-y-0 left-0 z-30 w-[82vw] max-w-xs md:w-64 flex flex-col border-r border-border/80 dark:border-border/60 bg-card dark:bg-[#16171b] md:bg-muted/25 md:dark:bg-card/50 min-h-0 shadow-2xl md:shadow-none">
            <div className="p-4 border-b border-border/80 dark:border-border/60 flex items-center justify-between gap-2 bg-card dark:bg-[#16171b] md:bg-transparent">
              <Button
                onClick={() => {
                  createNewSession()
                  if (typeof window !== 'undefined' && window.innerWidth < 768) {
                    setSidebarOpen(false)
                  }
                }}
                className="w-full justify-start gap-2 bg-background hover:bg-muted transition-colors shadow-xs"
                variant="outline"
                disabled={isCreatingSession}
              >
                <Plus className="h-4 w-4" />
                New Chat
              </Button>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setSidebarOpen(false)}
                className="h-8 w-8 p-0 md:hidden shrink-0"
              >
                <X className="h-4 w-4" />
              </Button>
            </div>
            <div className="flex-1 overflow-y-auto px-3" style={{ scrollbarGutter: 'stable' }}>
              <div className="space-y-1 py-3">
                {isSessionsLoading ? (
                  <div className="flex justify-center py-4">
                    <Loader2 className="animate-spin h-5 w-5 text-muted-foreground" />
                  </div>
                ) : sessions.map((s) => (
                  <div
                    key={s.id}
                    onClick={() => {
                      if (renamingSessionId !== s.id) {
                        setCurrentSessionId(s.id)
                        if (typeof window !== 'undefined' && window.innerWidth < 768) {
                          setSidebarOpen(false)
                        }
                      }
                    }}
                    className={`group flex items-start justify-between p-2.5 rounded-xl cursor-pointer transition-all ${currentSessionId === s.id ? 'bg-primary/10 border-primary/25 border shadow-xs text-primary' : 'hover:bg-muted/70 dark:hover:bg-muted/30 border border-transparent text-foreground'
                      }`}
                  >
                    {renamingSessionId === s.id ? (
                      <div className="flex items-center gap-1 w-full" onClick={(e) => e.stopPropagation()}>
                        <Input
                          value={renameSessionInput}
                          onChange={(e) => setRenameSessionInput(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') renameSession(s.id, renameSessionInput)
                            if (e.key === 'Escape') { setRenamingSessionId(null); setRenameSessionInput('') }
                          }}
                          onBlur={() => { setRenamingSessionId(null); setRenameSessionInput('') }}
                          maxLength={200}
                          className="text-sm h-8 py-1 px-2"
                          autoFocus
                        />
                      </div>
                    ) : (
                      <>
                        <div className="flex items-start gap-2 overflow-hidden min-w-0 flex-1">
                          <MessageSquare className={`h-4 w-4 flex-shrink-0 mt-0.5 ${currentSessionId === s.id ? 'text-primary' : 'text-muted-foreground'}`} />
                          <span className={`text-sm whitespace-normal break-words leading-tight ${currentSessionId === s.id ? 'font-semibold text-primary' : 'text-foreground'}`}>
                            {(s.title || 'Untitled Chat').slice(0, 50)}
                          </span>
                        </div>
                        <DropdownMenu>
                          <DropdownMenuTrigger asChild onClick={(e) => e.stopPropagation()}>
                            <button className="opacity-100 md:opacity-0 md:group-hover:opacity-100 p-1 hover:text-primary transition-all flex-shrink-0">
                              <MoreHorizontal className="h-3.5 w-3.5" />
                            </button>
                          </DropdownMenuTrigger>
                          <DropdownMenuContent align="end" onClick={(e) => e.stopPropagation()}>
                            <DropdownMenuItem
                              className="cursor-pointer"
                              onClick={() => { setRenamingSessionId(s.id); setRenameSessionInput(s.title) }}
                            >
                              <Pencil className="mr-2 h-4 w-4" />
                              Rename
                            </DropdownMenuItem>
                            <DropdownMenuItem
                              className="cursor-pointer text-destructive focus:text-destructive"
                              onClick={(e) => deleteSession(s.id, e as any)}
                            >
                              <Trash2 className="mr-2 h-4 w-4" />
                              Delete
                            </DropdownMenuItem>
                          </DropdownMenuContent>
                        </DropdownMenu>
                      </>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Chat Content */}
        <div className="flex-1 flex flex-col min-w-0 relative bg-background/50 dark:bg-[#0f1014]/70">
          <div
            ref={scrollRef}
            className="flex-1 overflow-y-auto overflow-x-hidden p-4 md:p-6 lg:p-8"
            style={{ scrollbarGutter: 'stable' }}
          >
            {!currentSessionId ? (
              <div className="h-full flex flex-col items-center justify-center text-center p-8 mt-20">
                <div className="w-16 h-16 bg-primary/10 rounded-2xl flex items-center justify-center mb-4">
                  <MessageSquarePlus className="w-8 h-8 text-primary" />
                </div>
                <h3 className="text-lg font-semibold mb-2">No active session</h3>
                <p className="text-sm text-muted-foreground max-w-xs mb-6">
                  Start a new conversation to begin discussing this material.
                </p>
                <Button onClick={createNewSession} disabled={isCreatingSession}>
                  <Plus className="mr-2 h-4 w-4" /> New Session
                </Button>
              </div>
            ) : messages.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-center p-8 mt-20">
                <div className="w-16 h-16 bg-primary/10 rounded-2xl flex items-center justify-center mb-4">
                  <MessageSquare className="w-8 h-8 text-primary" />
                </div>
                <h3 className="text-lg font-semibold mb-2">Start a conversation</h3>
                <p className="text-sm text-muted-foreground max-w-xs">
                  Ask questions about the material, request clarifications, or explore related topics.
                </p>
              </div>
            ) : (
              <div className="space-y-6 max-w-3xl lg:max-w-4xl mx-auto w-full">
                {messages.map((m, i) => {
                  const isLastMessage = i === messages.length - 1
                  const isStreamingActive = isLastMessage && m.role === 'assistant' && isStreaming

                  return (
                    <motion.div
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      key={m.id || i}
                      className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}
                      ref={m.role === 'user' ? lastUserMessageRef : undefined}
                    >
                      <div className={`max-w-[85%] rounded-2xl px-4 py-3 md:px-5 md:py-3.5 shadow-xs ${m.role === 'user'
                          ? 'bg-primary text-primary-foreground rounded-tr-none shadow-sm'
                          : 'bg-card dark:bg-[#18191e] border border-border/80 dark:border-border/60 text-foreground rounded-tl-none shadow-xs'
                        }`}>
                        {m.role === 'user' ? (
                          <p dir="auto" className="text-[16px] md:text-[17px] leading-relaxed whitespace-pre-wrap">{m.content}</p>
                        ) : !m.content && isStreamingActive ? (
                          <div className="flex items-center gap-2.5 py-1.5 px-1">
                            <div className="flex items-center gap-1.5">
                              <span className="h-2 w-2 rounded-full bg-primary animate-bounce [animation-delay:-0.3s]" />
                              <span className="h-2 w-2 rounded-full bg-primary animate-bounce [animation-delay:-0.15s]" />
                              <span className="h-2 w-2 rounded-full bg-primary animate-bounce" />
                            </div>
                            {currentQueryIntent === 'complex' && (
                              <span className="text-[14px] text-muted-foreground font-normal tracking-wide animate-in fade-in duration-300 select-none">
                                This may take some time
                              </span>
                            )}
                          </div>
                        ) : (
                          <div className="text-[16.5px] md:text-[17.5px] leading-relaxed [&_strong]:font-semibold [&_li]:mb-1">
                            {renderMarkdown(m.content)}
                            {isStreamingActive && (
                              <span className="inline-flex items-center gap-1 ml-2 align-middle">
                                <span className="h-1.5 w-1.5 rounded-full bg-primary animate-bounce [animation-delay:-0.3s]" />
                                <span className="h-1.5 w-1.5 rounded-full bg-primary animate-bounce [animation-delay:-0.15s]" />
                                <span className="h-1.5 w-1.5 rounded-full bg-primary animate-bounce" />
                              </span>
                            )}
                          </div>
                        )}
                      </div>
                    </motion.div>
                  )
                })}
                {isLoading && !isStreaming && (
                  <div className="flex justify-start">
                    <div className="bg-card dark:bg-[#18191e] border border-border/80 dark:border-border/60 rounded-2xl rounded-tl-none px-4 py-3 md:px-5 md:py-3.5 flex items-center gap-2.5 shadow-xs">
                      <div className="flex items-center gap-1.5 py-1 px-0.5">
                        <span className="h-2 w-2 rounded-full bg-primary animate-bounce [animation-delay:-0.3s]" />
                        <span className="h-2 w-2 rounded-full bg-primary animate-bounce [animation-delay:-0.15s]" />
                        <span className="h-2 w-2 rounded-full bg-primary animate-bounce" />
                      </div>
                      {currentQueryIntent === 'complex' && (
                        <span className="text-[14px] text-muted-foreground font-normal tracking-wide animate-in fade-in duration-300 select-none">
                          This may take some time
                        </span>
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Input */}
          <div className="bg-transparent px-4 pb-4 md:px-6 md:pb-6 pt-1 shrink-0">
            <form
              onSubmit={(e) => { e.preventDefault(); sendMessage() }}
              className="max-w-3xl lg:max-w-4xl mx-auto"
            >
              {/* Unified single container */}
              <div className="rounded-2xl border border-border/80 dark:border-border/60 bg-card/95 dark:bg-[#18191e] p-2.5 md:p-3 shadow-sm transition-all duration-200 focus-within:border-primary/60 focus-within:ring-2 focus-within:ring-primary/20 focus-within:bg-card dark:focus-within:bg-[#1c1d23] dark:focus-within:border-primary/50">
                <Textarea
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder={
                    !currentSessionId
                      ? 'Create a session to start chatting'
                      : asrLang === 'ar'
                      ? 'اسأل أي شيء...'
                      : 'Ask anything...'
                  }
                  dir={asrLang === 'ar' ? 'rtl' : 'ltr'}
                  disabled={!currentSessionId}
                  className="w-full bg-transparent border-0 focus-visible:ring-0 focus-visible:ring-offset-0 focus:outline-none focus:ring-0 min-h-[63px] max-h-[160px] resize-none py-1.5 px-3 md:py-2 md:px-3 text-[16px] md:text-[17px] leading-relaxed placeholder:text-muted-foreground/60 shadow-none text-foreground"
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault()
                      sendMessage()
                    }
                  }}
                />

                {/* Action bar — sits inline inside the container */}
                <div className="flex items-center justify-between pt-1.5 px-1 bg-transparent">
                  {/* Left: EN | AR segmented language toggle */}
                  <div className="flex items-center gap-1 bg-muted/60 dark:bg-muted/30 border border-border/70 dark:border-border/60 rounded-lg p-0.5">
                    <button
                      type="button"
                      id="asr-lang-en"
                      onClick={() => setAsrLang('en')}
                      disabled={isRecording || isTranscribing}
                      className={`px-3 py-1 rounded-md text-xs font-semibold transition-all ${
                        asrLang === 'en'
                          ? 'bg-primary text-primary-foreground shadow-xs'
                          : 'text-muted-foreground hover:text-foreground'
                      }`}
                    >
                      EN
                    </button>
                    <button
                      type="button"
                      id="asr-lang-ar"
                      onClick={() => setAsrLang('ar')}
                      disabled={isRecording || isTranscribing}
                      className={`px-3 py-1 rounded-md text-xs font-semibold transition-all ${
                        asrLang === 'ar'
                          ? 'bg-primary text-primary-foreground shadow-xs'
                          : 'text-muted-foreground hover:text-foreground'
                      }`}
                    >
                      AR
                    </button>
                  </div>

                  {/* Right: Mic + Send */}
                  <div className="flex items-center gap-1.5">
                    {isRecording && (
                      <button
                        type="button"
                        id="asr-discard-button"
                        onClick={() => {
                          isDiscardedRef.current = true
                          mediaRecorderRef.current?.stop()
                          setIsRecording(false)
                        }}
                        className="h-9 w-9 rounded-lg flex items-center justify-center transition-all hover:bg-destructive/10 text-muted-foreground hover:text-destructive"
                        title="Discard recording"
                      >
                        <X className="h-4 w-4" />
                      </button>
                    )}

                    {/* Mic button */}
                    <button
                      type="button"
                      id="asr-mic-button"
                      disabled={!currentSessionId || isTranscribing}
                      onClick={async () => {
                        if (isRecording) {
                          // Stop recording
                          mediaRecorderRef.current?.stop()
                          setIsRecording(false)
                        } else {
                          // Start recording
                          isDiscardedRef.current = false
                          try {
                            const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
                            audioChunksRef.current = []
                            const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
                              ? 'audio/webm;codecs=opus'
                              : 'audio/webm'
                            const recorder = new MediaRecorder(stream, { mimeType })
                            mediaRecorderRef.current = recorder

                            recorder.ondataavailable = (e) => {
                              if (e.data.size > 0) audioChunksRef.current.push(e.data)
                            }

                            recorder.onstop = async () => {
                              // Stop all mic tracks
                              stream.getTracks().forEach(t => t.stop())

                              if (isDiscardedRef.current) {
                                audioChunksRef.current = []
                                return
                              }

                              const blob = new Blob(audioChunksRef.current, { type: mimeType })
                              audioChunksRef.current = []
                              if (blob.size === 0) {
                                toast.error('No audio recorded. Please try again.')
                                return
                              }
                              setIsTranscribing(true)
                              try {
                                const { transcript } = await asrAPI.transcribe(blob, asrLang)
                                if (transcript.trim()) {
                                  setInput(prev => prev ? `${prev} ${transcript}` : transcript)
                                } else {
                                  toast.error(asrLang === 'ar'
                                    ? 'لم يتم التعرف على الصوت. حاول مرة أخرى.'
                                    : 'Could not understand audio. Please try again.')
                                }
                              } catch (err: any) {
                                toast.error(err.message || 'Transcription failed')
                              } finally {
                                setIsTranscribing(false)
                              }
                            }

                            recorder.start()
                            setIsRecording(true)
                          } catch (err) {
                            toast.error('Microphone access denied. Please allow microphone permissions.')
                          }
                        }
                      }}
                      className={`relative h-9 w-9 rounded-lg flex items-center justify-center transition-all ${
                        isTranscribing
                          ? 'bg-muted text-muted-foreground cursor-wait'
                          : isRecording
                          ? 'bg-red-500 text-white shadow-md'
                          : !currentSessionId
                          ? 'text-muted-foreground/40 cursor-not-allowed'
                          : 'hover:bg-muted text-muted-foreground hover:text-foreground'
                      }`}
                      title={isRecording ? 'Stop recording' : `Record voice (${asrLang === 'en' ? 'English' : 'Arabic'})`}
                    >
                      {isTranscribing ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : isRecording ? (
                        <>
                          {/* Pulse ring when recording */}
                          <span className="absolute inset-0 rounded-lg bg-red-400 opacity-40 animate-ping" />
                          <MicOff className="h-4 w-4 relative" />
                        </>
                      ) : (
                        <Mic className="h-4.5 w-4.5" />
                      )}
                    </button>

                    {/* Send button */}
                    <Button
                      type="submit"
                      id="chat-send-button"
                      disabled={isLoading || input.trim().length < 2 || !currentSessionId}
                      size="icon"
                      className="h-9 w-9 rounded-lg shadow-xs"
                    >
                      {isLoading ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : (
                        <Send className="h-4 w-4" />
                      )}
                    </Button>
                  </div>
                </div>
              </div>
            </form>
          </div>
        </div>
      </div>
    </div>
  )
}

function QuizTab({ materialId, sourceType, topic, materialTitle, isGenerating, setIsGenerating }: {
  materialId: string
  sourceType: string
  topic?: string
  materialTitle: string
  isGenerating: boolean
  setIsGenerating: (v: boolean) => void
}) {
  const [difficulty, setDifficulty] = useState<'easy' | 'medium' | 'hard'>('medium')
  const [mcqCount, setMcqCount] = useState(10)
  const [tfCount, setTfCount] = useState(5)
  const [mcqCountInput, setMcqCountInput] = useState('10')
  const [tfCountInput, setTfCountInput] = useState('5')
  const [questions, setQuestions] = useState<QuizQuestion[]>([])
  const [quizId, setQuizId] = useState<string | null>(null)
  const [answers, setAnswers] = useState<Record<string, string>>({})
  const [result, setResult] = useState<QuizResult | null>(null)
  const [isLoadingExistingQuiz, setIsLoadingExistingQuiz] = useState(true)
  const { updateUser } = useAuth()

  const refreshUsage = async () => {
    try {
      const data = await usageAPI.getUsage()
      updateUser({ usage: data })
      localStorage.setItem('usage_cache', JSON.stringify(data))
    } catch (err) {
      console.error('Failed to refresh usage:', err)
    }
  }

  const clampCount = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))
  const pollingRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const isMounted = useRef(true)
  const pendingQuizBaselineIdRef = useRef<string | null>(null)
  const getQuizDraftKey = (id: string) => `quiz_draft_${materialId}_${id}`

  const clearQuizDraft = (id?: string | null) => {
    if (!id) return
    localStorage.removeItem(getQuizDraftKey(id))
  }

  const readQuizDraft = (id: string, quizQuestions: QuizQuestion[]) => {
    try {
      const raw = localStorage.getItem(getQuizDraftKey(id))
      if (!raw) return {}
      const parsed = JSON.parse(raw) as { answers?: Record<string, string> }
      const validQuestionIds = new Set(quizQuestions.map((q) => q.id))
      return Object.fromEntries(
        Object.entries(parsed.answers || {}).filter(
          ([questionId, value]) => validQuestionIds.has(questionId) && typeof value === 'string' && value.trim()
        )
      ) as Record<string, string>
    } catch {
      return {}
    }
  }

  const stopQuizGenerating = () => {
    setIsGenerating(false)
    pendingQuizBaselineIdRef.current = null
    localStorage.removeItem(`generating_quiz_${materialId}`)
    if (pollingRef.current) {
      clearInterval(pollingRef.current)
      pollingRef.current = null
    }
  }

  useEffect(() => { setMcqCountInput(String(mcqCount)) }, [mcqCount])
  useEffect(() => { setTfCountInput(String(tfCount)) }, [tfCount])

  // ── Parse quiz data from backend format ──────────────
  const parseQuizData = (rawQuiz: any): QuizQuestion[] => {
    const mcqQuestions: QuizQuestion[] = (rawQuiz.mcq || []).map((q: any, i: number) => ({
      id: `q-mcq-${i}`,
      type: 'mcq' as const,
      question: q.question || '',
      options: q.options || [],
      correct_answer: q.answer || '',
      explanation: q.explanation || '',
    }))

    const tfQuestions: QuizQuestion[] = (rawQuiz.tf || []).map((q: any, i: number) => ({
      id: `q-tf-${i}`,
      type: 'true_false' as const,
      question: q.question || '',
      options: undefined,
      correct_answer: q.answer || '',
      explanation: q.explanation || '',
    }))

    return [...mcqQuestions, ...tfQuestions]
  }

  useEffect(() => {
    isMounted.current = true
    return () => { isMounted.current = false }
  }, [])

  const startQuizPoller = (baselineQuizId?: string | null) => {
    if (pollingRef.current) return
    pendingQuizBaselineIdRef.current = baselineQuizId ?? null
    pollingRef.current = setInterval(async () => {
      try {
        const quizzes = await quizAPI.list(materialId)
        if (quizzes.length > 0 && isMounted.current) {
          const latest = quizzes[quizzes.length - 1]
          if (pendingQuizBaselineIdRef.current && latest.id === pendingQuizBaselineIdRef.current) {
            return
          }
          setQuizId(latest.id)
          const rawQuiz = latest.quiz_data || latest.quiz
          if (rawQuiz) {
            const formatted = parseQuizData(rawQuiz)
            if (formatted.length > 0) {
              setQuestions(formatted)
              setAnswers(readQuizDraft(latest.id, formatted))
            }
          }
          setResult(null)
          stopQuizGenerating()
          refreshUsage()
        }
      } catch { }
    }, 5000)
  }

  // ── Load existing quiz on mount ──────────────────────
  useEffect(() => {
    const checkStatus = async () => {
      const wasGenerating = localStorage.getItem(`generating_quiz_${materialId}`) === 'true'
      setIsLoadingExistingQuiz(true)

      try {
        const quizzes = await quizAPI.list(materialId)
        const latest = quizzes.length > 0 ? quizzes[quizzes.length - 1] : null

        if (wasGenerating) {
          setIsGenerating(true)
          setQuestions([])
          setAnswers({})
          setResult(null)
          startQuizPoller(latest?.id ?? null)
        }

        if (latest) {
          const rawQuiz = latest.quiz_data || latest.quiz
          const formatted = rawQuiz ? parseQuizData(rawQuiz) : []
          let latestResult: QuizResult | null = null

          try {
            const results = await quizAPI.getResults(latest.id)
            if (results.length > 0 && !wasGenerating) {
              const lastResult = results[results.length - 1].results
              if (lastResult) latestResult = lastResult as QuizResult
            }
          } catch { }

          setQuizId(latest.id)
          if (!wasGenerating) {
            setQuestions(formatted)
            if (latestResult) {
              clearQuizDraft(latest.id)
              setAnswers({})
            } else {
              setAnswers(readQuizDraft(latest.id, formatted))
            }
            setResult(latestResult)
          }
        }
      } catch { }
      finally {
        if (isMounted.current) {
          setIsLoadingExistingQuiz(false)
        }
      }
    }
    checkStatus()

    return () => {
      if (pollingRef.current) clearInterval(pollingRef.current)
    }
  }, [materialId, sourceType])

  const isGeneratingQuizRef = useRef(false)

  // ── Generate quiz ────────────────────────────────────
  const generateQuiz = async () => {
    if (isGeneratingQuizRef.current) return
    isGeneratingQuizRef.current = true

    const idemScope = `quiz_gen:${materialId}:${difficulty}:${mcqCount}:${tfCount}:${sourceType}:${topic || ''}`
    const idemKey = getOrCreateIdempotencyKey(idemScope)

    const baselineQuizId = quizId
    setIsGenerating(true)
    setQuestions([])
    setResult(null)
    setAnswers({})
    setQuizId(null)
    localStorage.setItem(`generating_quiz_${materialId}`, 'true')
    startQuizPoller(baselineQuizId)

    let generated = false

    try {
      const data = await quizAPI.generate(
        difficulty,
        mcqCount,
        tfCount,
        sourceType,
        materialId,
        topic,
        idemKey,
      )
      clearIdempotencyKey(idemScope)
      if (isMounted.current) {
        generated = true
        setQuizId(data.quiz_id)
        const formatted = parseQuizData(data.quiz)
        if (formatted.length > 0) {
          setQuestions(formatted)
          setAnswers(readQuizDraft(data.quiz_id, formatted))
          stopQuizGenerating()
          toast.success('Quiz generated!')
          refreshUsage()
        } else {
          throw new Error('No questions returned')
        }
      }
    } catch (err: any) {
      // Show the server's exact error message so users see "Daily limit reached"
      const msg: string = err?.message || 'Failed to generate quiz. Please try again.'
      toast.error(msg)
      // Always refresh usage on failure
      refreshUsage()
    } finally {
      isGeneratingQuizRef.current = false
      if (isMounted.current && !generated) {
        stopQuizGenerating()
      }
    }
  }

  // ── Submit ───────────────────────────────────────────
  const submitQuiz = () => {
    const results: QuizResult['answers'] = questions.map((q) => ({
      question_id: q.id,
      user_answer: answers[q.id] || '',
      correct_answer: q.correct_answer,
      is_correct: (answers[q.id] || '').toLowerCase() === q.correct_answer.toLowerCase(),
    }))
    const correct = results.filter((r) => r.is_correct).length
    const resultData: QuizResult = {
      total: questions.length,
      correct,
      incorrect: questions.length - correct,
      score: Math.round((correct / questions.length) * 100),
      answers: results,
    }
    setResult(resultData)
    if (quizId) {
      clearQuizDraft(quizId)
      const saveScope = `quiz_save:${quizId}`
      const saveKey = getOrCreateIdempotencyKey(saveScope)
      quizAPI
        .saveResult(quizId, resultData as unknown as Record<string, unknown>, saveKey)
        .then(() => clearIdempotencyKey(saveScope))
        .catch(() => { })
    }
    toast.success(`Quiz completed! Score: ${resultData.score}%`)
  }

  const resetQuiz = () => {
    clearQuizDraft(quizId)
    setQuestions([])
    setAnswers({})
    setResult(null)
  }

  useEffect(() => {
    if (!quizId || questions.length === 0 || result) return

    const validQuestionIds = new Set(questions.map((q) => q.id))
    const filteredAnswers = Object.fromEntries(
      Object.entries(answers).filter(
        ([questionId, value]) => validQuestionIds.has(questionId) && typeof value === 'string' && value.trim()
      )
    )

    if (Object.keys(filteredAnswers).length === 0) {
      clearQuizDraft(quizId)
      return
    }

    localStorage.setItem(getQuizDraftKey(quizId), JSON.stringify({ answers: filteredAnswers }))
  }, [answers, questions, quizId, result])

  // ── Export PDF ───────────────────────────────────────
  const handleExportPDF = () => {
    if (!result) return
    const questionsHtml = questions.map((q, i) => {
      const answer = result.answers.find((a) => a.question_id === q.id)
      return `
        <div class="question-card ${answer?.is_correct ? 'correct' : 'incorrect'}">
          <div class="question-header">
            <span class="q-badge">${q.type === 'mcq' ? 'MCQ' : 'T/F'}</span>
            <p class="q-text">${i + 1}. ${q.question}</p>
          </div>
          ${q.options ? q.options.map((o) => `<div class="option">${o === q.correct_answer ? '✓ ' : ''}${o}</div>`).join('') : ''}
          <div class="result-text ${answer?.is_correct ? 'correct' : 'incorrect'}">
            ${answer?.is_correct ? '✓ Correct' : `✗ Incorrect — Correct Answer: ${q.correct_answer}`}
          </div>
        </div>`
    }).join('')
    const html = `
      <div class="stats">
        <div class="stat"><div class="stat-value">${result.score}%</div><div class="stat-label">Score</div></div>
        <div class="stat success"><div class="stat-value">${result.correct}</div><div class="stat-label">Correct</div></div>
        <div class="stat error"><div class="stat-value">${result.incorrect}</div><div class="stat-label">Incorrect</div></div>
      </div>${questionsHtml}`
    printAsPDF(`Quiz Results - ${materialTitle}`, html)
  }

  // ── Results view ─────────────────────────────────────
  if (isLoadingExistingQuiz && !isGenerating) {
    return (
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}>
        <Card>
          <CardContent className="py-16">
            <div className="flex flex-col items-center gap-3">
              <Loader2 className="h-6 w-6 text-primary animate-spin" />
              <p className="text-sm text-muted-foreground text-center">
                Loading your latest quiz...
              </p>
            </div>
          </CardContent>
        </Card>
      </motion.div>
    )
  }

  if (result && questions.length > 0) {
    return (
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between">
            <div>
              <CardTitle className="flex items-center gap-2">
                {result.score >= 70
                  ? <CheckCircle2 className="h-6 w-6 text-green-500" />
                  : <XCircle className="h-6 w-6 text-red-500" />}
                Quiz Results
              </CardTitle>
              <CardDescription>
                {result.correct} of {result.total} correct
              </CardDescription>
            </div>
            <Button variant="outline" size="sm" onClick={handleExportPDF}>
              <Printer className="mr-2 h-4 w-4" />Export PDF
            </Button>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-3 gap-4 mb-6">
              <div className="text-center p-4 bg-muted rounded-xl">
                <p className="text-3xl font-bold">{result.score}%</p>
                <p className="text-sm text-muted-foreground">Score</p>
              </div>
              <div className="text-center p-4 bg-green-500/10 rounded-xl">
                <p className="text-3xl font-bold text-green-600">{result.correct}</p>
                <p className="text-sm text-muted-foreground">Correct</p>
              </div>
              <div className="text-center p-4 bg-red-500/10 rounded-xl">
                <p className="text-3xl font-bold text-red-600">{result.incorrect}</p>
                <p className="text-sm text-muted-foreground">Incorrect</p>
              </div>
            </div>

            {/* Per-question breakdown */}
            <div className="space-y-3">
              {questions.map((question, index) => {
                const answer = result.answers.find((a) => a.question_id === question.id)
                return (
                  <div
                    key={question.id}
                    className={`p-4 rounded-xl border ${answer?.is_correct
                      ? 'border-green-500/30 bg-green-500/5'
                      : 'border-red-500/30 bg-red-500/5'
                      }`}
                  >
                    <div className="flex items-start gap-2">
                      {answer?.is_correct
                        ? <CheckCircle2 className="h-5 w-5 text-green-500 mt-0.5 flex-shrink-0" />
                        : <XCircle className="h-5 w-5 text-red-500 mt-0.5 flex-shrink-0" />}
                      <div className="flex-1">
                        <div className="flex items-center gap-2 mb-1">
                          <Badge variant="outline" className="text-xs">
                            {question.type === 'mcq' ? 'MCQ' : 'True/False'}
                          </Badge>
                          <p
                            className="font-medium text-foreground"
                            dangerouslySetInnerHTML={{ __html: `${index + 1}. ` + sanitizeMathHtml(formatInlineMd(question.question)) }}
                          />
                        </div>
                        <p className="text-sm text-muted-foreground">
                          Your answer: <span className="font-medium">{answer?.user_answer || 'Not answered'}</span>
                        </p>
                        {!answer?.is_correct && (
                          <p className="text-sm text-green-600 mt-0.5">
                            Correct: <span className="font-medium">{question.correct_answer}</span>
                          </p>
                        )}
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
            <Button onClick={resetQuiz} className="w-full mt-6">Try Another Quiz</Button>
          </CardContent>
        </Card>
      </motion.div>
    )
  }

  // ── Active quiz view ─────────────────────────────────
  if (questions.length > 0) {
    const mcqQuestions = questions.filter((q) => q.type === 'mcq')
    const tfQuestions = questions.filter((q) => q.type === 'true_false')
    return (
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
        <Card>
          <CardHeader>
            <CardTitle>Quiz</CardTitle>
            <CardDescription className="flex items-center gap-2">
              <Badge variant="outline">{mcqQuestions.length} MCQ</Badge>
              <Badge variant="outline">{tfQuestions.length} True/False</Badge>
              <Badge variant="outline">{difficulty.charAt(0).toUpperCase() + difficulty.slice(1)}</Badge>
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-6">
            {questions.map((question, index) => (
              <div key={question.id} className="space-y-3 pb-4 border-b last:border-0">
                <div className="flex items-center gap-2">
                  <Badge variant="secondary" className="text-xs flex-shrink-0">
                    {question.type === 'mcq' ? 'MCQ' : 'T/F'}
                  </Badge>
                  <p
                    className="font-medium text-foreground"
                    dangerouslySetInnerHTML={{ __html: `${index + 1}. ` + sanitizeMathHtml(formatInlineMd(question.question)) }}
                  />
                </div>
                {question.type === 'mcq' ? (
                  <RadioGroup
                    value={answers[question.id] || ''}
                    onValueChange={(value) => setAnswers((prev) => ({ ...prev, [question.id]: value }))}
                    className="space-y-2 ml-2"
                  >
                    {question.options?.map((option, optIndex) => (
                      <div key={optIndex} className="flex items-center space-x-2">
                        <RadioGroupItem value={option} id={`${question.id}-${optIndex}`} />
                        <Label
                          htmlFor={`${question.id}-${optIndex}`}
                          className="cursor-pointer flex-1"
                          dangerouslySetInnerHTML={{ __html: sanitizeMathHtml(formatInlineMd(option)) }}
                        />
                      </div>
                    ))}
                  </RadioGroup>
                ) : (
                  <RadioGroup
                    value={answers[question.id] || ''}
                    onValueChange={(value) => setAnswers((prev) => ({ ...prev, [question.id]: value }))}
                    className="flex gap-6 ml-2"
                  >
                    {['True', 'False'].map((opt) => (
                      <div key={opt} className="flex items-center space-x-2">
                        <RadioGroupItem value={opt} id={`${question.id}-${opt}`} />
                        <Label htmlFor={`${question.id}-${opt}`} className="cursor-pointer">{opt}</Label>
                      </div>
                    ))}
                  </RadioGroup>
                )}
              </div>
            ))}
          </CardContent>
        </Card>
        <Button
          onClick={submitQuiz}
          disabled={Object.keys(answers).length !== questions.length}
          className="w-full"
          size="lg"
        >
          Submit Answers ({Object.keys(answers).length}/{questions.length} answered)
        </Button>
      </motion.div>
    )
  }

  // ── Config view ──────────────────────────────────────
  return (
    <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}>
      <Card>
        <CardHeader>
          <CardTitle>Generate Quiz</CardTitle>
          <CardDescription>Configure your quiz and test your knowledge</CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">

          {/* Difficulty */}
          <div className="space-y-3">
            <Label className="text-base font-semibold">Difficulty</Label>
            <div className="flex gap-2">
              {(['easy', 'medium', 'hard'] as const).map((level) => (
                <Button
                  key={level}
                  variant={difficulty === level ? 'default' : 'outline'}
                  onClick={() => setDifficulty(level)}
                  className="flex-1"
                >
                  {level.charAt(0).toUpperCase() + level.slice(1)}
                </Button>
              ))}
            </div>
          </div>

          {/* Question Count Selectors */}
          <div className="space-y-6">
            <div className="flex flex-col gap-4">
              {/* MCQ Counter */}
              <div className="flex items-center justify-between p-4 rounded-2xl border border-border/50 bg-muted/30">
                <div className="flex flex-col">
                  <span className="text-base font-semibold">Multiple Choice</span>
                  <span className="text-sm text-muted-foreground">Range: 1-40</span>
                </div>
                <div className="flex items-center gap-4">
                  <Button
                    variant="outline"
                    size="icon"
                    className="h-8 w-8 rounded-full"
                    onClick={() => setMcqCount(Math.max(1, mcqCount - 1))}
                    disabled={mcqCount <= 1}
                  >
                    <Minus className="h-4 w-4" />
                  </Button>
                  <Input
                    type="number"
                    min={1}
                    max={40}
                    value={mcqCountInput}
                    onChange={(e) => {
                      const next = e.target.value
                      setMcqCountInput(next)
                      if (!next.trim()) return
                      const parsed = parseInt(next, 10)
                      if (!Number.isNaN(parsed)) {
                        setMcqCount(clampCount(parsed, 1, 40))
                      }
                    }}
                    onBlur={() => {
                      const parsed = parseInt(mcqCountInput, 10)
                      const clamped = clampCount(Number.isNaN(parsed) ? 1 : parsed, 1, 40)
                      setMcqCount(clamped)
                      setMcqCountInput(String(clamped))
                    }}
                    className="text-2xl font-bold w-16 text-center h-10 px-2 [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none"
                  />
                  <Button
                    variant="outline"
                    size="icon"
                    className="h-8 w-8 rounded-full"
                    onClick={() => setMcqCount(Math.min(40, mcqCount + 1))}
                    disabled={mcqCount >= 40}
                  >
                    <Plus className="h-4 w-4" />
                  </Button>
                </div>
              </div>

              {/* T/F Counter */}
              <div className="flex items-center justify-between p-4 rounded-2xl border border-border/50 bg-muted/30">
                <div className="flex flex-col">
                  <span className="text-base font-semibold">True / False</span>
                  <span className="text-sm text-muted-foreground">Range: 1-20</span>
                </div>
                <div className="flex items-center gap-4">
                  <Button
                    variant="outline"
                    size="icon"
                    className="h-8 w-8 rounded-full"
                    onClick={() => setTfCount(Math.max(1, tfCount - 1))}
                    disabled={tfCount <= 1}
                  >
                    <Minus className="h-4 w-4" />
                  </Button>
                  <Input
                    type="number"
                    min={1}
                    max={20}
                    value={tfCountInput}
                    onChange={(e) => {
                      const next = e.target.value
                      setTfCountInput(next)
                      if (!next.trim()) return
                      const parsed = parseInt(next, 10)
                      if (!Number.isNaN(parsed)) {
                        setTfCount(clampCount(parsed, 1, 20))
                      }
                    }}
                    onBlur={() => {
                      const parsed = parseInt(tfCountInput, 10)
                      const clamped = clampCount(Number.isNaN(parsed) ? 1 : parsed, 1, 20)
                      setTfCount(clamped)
                      setTfCountInput(String(clamped))
                    }}
                    className="text-2xl font-bold w-16 text-center h-10 px-2 [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none"
                  />
                  <Button
                    variant="outline"
                    size="icon"
                    className="h-8 w-8 rounded-full"
                    onClick={() => setTfCount(Math.min(20, tfCount + 1))}
                    disabled={tfCount >= 20}
                  >
                    <Plus className="h-4 w-4" />
                  </Button>
                </div>
              </div>
            </div>

            {/* Total Row */}
            <div className="pt-4 border-t border-border/50">
              <div className="flex items-center justify-between px-4 py-3 rounded-xl bg-primary/10 border border-primary/20">
                <span className="text-base font-semibold">Total Questions</span>
                <span className="text-xl font-bold text-primary">{mcqCount + tfCount}</span>
              </div>
            </div>
          </div>

          <Button onClick={generateQuiz} disabled={isGenerating} className="w-full" size="lg">
            {isGenerating ? (
              <><Loader2 className="mr-2 h-4 w-4 animate-spin" />Generating Quiz...</>
            ) : (
              <><Brain className="mr-2 h-4 w-4" />Generate Quiz ({mcqCount + tfCount} questions)</>
            )}
          </Button>
        </CardContent>
      </Card>
    </motion.div>
  )
}
