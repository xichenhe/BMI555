# Builds a deck from a spec written by build_content.py through PowerPoint (COM), then exports every
# slide to a render folder and reports text that does not fit its box.
#
# BMI555_Final_Presentation.pptx is edited by hand since 2026-12-09 and is NEVER written by this script:
# -OutName must be given, and that name (or any deck that is open in PowerPoint) is refused.
# Nothing outside the presentation folder is changed.
#
# Run from PowerShell (scripts may be blocked by the execution policy, so the file is read and run as a block):
#   & ([scriptblock]::Create((Get-Content -Raw -Encoding UTF8 .\presentation\build_deck.ps1))) -Here (Resolve-Path .\presentation).Path -SpecName deck_spec_updated_slides.json -OutName BMI555_Final_Presentation_updated_slides.pptx -RenderName render_updated_slides
param(
    [string]$Here = $PSScriptRoot,
    [string]$SpecName = "deck_spec.json",
    [string]$OutName = "",
    [string]$RenderName = "render",
    [switch]$NoRender
)

$ErrorActionPreference = "Stop"
$PROTECTED = @("BMI555_Final_Presentation.pptx")      # the deck the user edits by hand
if (-not $OutName) { throw "Give -OutName (a new file name). This script has no default output, so that it cannot overwrite a deck by accident." }
if ($OutName -ne (Split-Path $OutName -Leaf)) { throw "-OutName is a file name inside the presentation folder, not a path." }
if ($PROTECTED -contains $OutName) { throw "$OutName is the deck the user edits by hand. This script never writes it; choose another -OutName." }
$out = Join-Path $Here $OutName
if (Test-Path -LiteralPath (Join-Path $Here ('~$' + $OutName))) { throw "$OutName is open in PowerPoint (lock file found). Close it or choose another -OutName." }
$spec = Get-Content -Raw -Encoding UTF8 (Join-Path $Here $SpecName) | ConvertFrom-Json
$renderDir = Join-Path $Here $RenderName
if (-not (Test-Path $renderDir)) { New-Item -ItemType Directory -Path $renderDir | Out-Null }

$FONT = $spec.font
$IN = 72.0                      # points per inch
$SLIDE_W = 13.333 * $IN
$SLIDE_H = 7.5 * $IN

function ConvertTo-Bgr([string]$hex) {
    # PowerPoint colours are BGR integers
    $r = [Convert]::ToInt32($hex.Substring(0, 2), 16)
    $g = [Convert]::ToInt32($hex.Substring(2, 2), 16)
    $b = [Convert]::ToInt32($hex.Substring(4, 2), 16)
    return ($b * 65536 + $g * 256 + $r)
}

function Set-Paragraphs($shape, $paras) {
    $tf = $shape.TextFrame2
    $tf.WordWrap = -1
    $tf.AutoSize = 0
    $tf.MarginLeft = 0; $tf.MarginRight = 0; $tf.MarginTop = 0; $tf.MarginBottom = 0
    $tf.VerticalAnchor = 1
    $texts = @($paras | ForEach-Object { $_.text })
    $tf.TextRange.Text = ($texts -join "`r")
    $i = 0
    foreach ($p in $paras) {
        $i++
        $par = $tf.TextRange.Paragraphs($i)
        $par.Font.Name = $FONT
        $par.Font.Size = [single]$p.size
        $par.Font.Bold = $(if ($p.bold) { -1 } else { 0 })
        $par.Font.Fill.ForeColor.RGB = (ConvertTo-Bgr $p.color)
        $pf = $par.ParagraphFormat
        $pf.SpaceAfter = [single]$p.after
        if ($null -ne $p.before) { $pf.SpaceBefore = [single]$p.before } else { $pf.SpaceBefore = 0 }
        $pf.SpaceWithin = 1.0
        $pf.Alignment = $(switch ($p.align) { "center" { 2 } "right" { 3 } default { 1 } })
        if ($p.bullet) {
            if ($p.level -ge 1) {
                $pf.LeftIndent = 44; $pf.FirstLineIndent = -16
                $pf.Bullet.Visible = -1
                $pf.Bullet.UseTextFont = -1
                $pf.Bullet.Character = 8211
            } else {
                $pf.LeftIndent = 20; $pf.FirstLineIndent = -20
                $pf.Bullet.Visible = -1
                $pf.Bullet.UseTextFont = -1
                $pf.Bullet.Character = 8226
            }
            $pf.Bullet.UseTextColor = -1
        } else {
            $pf.Bullet.Visible = 0
            $pf.LeftIndent = 0; $pf.FirstLineIndent = 0
        }
    }
}

function Add-TextBox($slide, $el) {
    $shape = $slide.Shapes.AddTextbox(1, $el.x * $IN, $el.y * $IN, $el.w * $IN, $el.h * $IN)
    $shape.Name = $el.name
    Set-Paragraphs $shape @($el.paras)
    # a new text box shrinks to one line before auto-size is switched off: give it its box back
    $shape.Left = [single]($el.x * $IN); $shape.Top = [single]($el.y * $IN)
    $shape.Width = [single]($el.w * $IN); $shape.Height = [single]($el.h * $IN)
    return $shape
}

function Add-Table($slide, $el) {
    $rows = @($el.rows)
    $nRows = $rows.Count
    $nCols = @($el.widths).Count
    $total = 0.0
    foreach ($w in $el.widths) { $total += $w }
    $shape = $slide.Shapes.AddTable($nRows, $nCols, $el.x * $IN, $el.y * $IN, $total * $IN, $nRows * $el.row_h * $IN)
    $shape.Name = $el.name
    $tbl = $shape.Table
    try { $tbl.ApplyStyle("{2D5ABB26-0587-4C30-8999-92F81FD0307C}", $false) } catch { Write-Host "  (table style not applied: $($_.Exception.Message))" }
    for ($c = 1; $c -le $nCols; $c++) { $tbl.Columns($c).Width = @($el.widths)[$c - 1] * $IN }
    $black = ConvertTo-Bgr "1A1A1A"
    for ($r = 1; $r -le $nRows; $r++) {
        $row = @($rows[$r - 1])
        for ($c = 1; $c -le $nCols; $c++) {
            $cell = $tbl.Cell($r, $c)
            $cell.Shape.Fill.Visible = 0
            $tf = $cell.Shape.TextFrame
            $tf.MarginLeft = 5; $tf.MarginRight = 5; $tf.MarginTop = 3; $tf.MarginBottom = 3
            $tf.VerticalAnchor = 3
            $tr = $tf.TextRange
            $tr.Text = [string]$row[$c - 1]
            $tr.Font.Name = $FONT
            $tr.Font.Size = [single]$el.size
            $tr.Font.Bold = $(if ($r -eq 1) { -1 } else { 0 })
            $tr.Font.Color.RGB = $black
            $tr.ParagraphFormat.Alignment = $(switch (@($el.align)[$c - 1]) { "center" { 2 } "right" { 3 } default { 1 } })
            # plain rules: above and below the header row, below the last row
            foreach ($side in 1, 2, 3, 4) { $cell.Borders($side).Visible = 0 }
            if ($r -eq 1) {
                $b = $cell.Borders(1); $b.Visible = -1; $b.ForeColor.RGB = $black; $b.Weight = 1.5
                $b = $cell.Borders(3); $b.Visible = -1; $b.ForeColor.RGB = $black; $b.Weight = 0.75
            }
            if ($r -eq $nRows) {
                $b = $cell.Borders(3); $b.Visible = -1; $b.ForeColor.RGB = $black; $b.Weight = 1.5
            }
        }
        $tbl.Rows($r).Height = $el.row_h * $IN
    }
    return $shape
}

$wasRunning = @(Get-Process POWERPNT -ErrorAction SilentlyContinue).Count -gt 0
$app = New-Object -ComObject PowerPoint.Application
$pres = $null
$problems = New-Object System.Collections.Generic.List[string]
try {
    $pres = $app.Presentations.Add(0)                 # 0 = no window
    $pres.PageSetup.SlideWidth = $SLIDE_W
    $pres.PageSetup.SlideHeight = $SLIDE_H
    $dark = ConvertTo-Bgr "1A1A1A"
    $grey = ConvertTo-Bgr "595959"

    $n = 0
    foreach ($s in $spec.slides) {
        $n++
        $slide = $pres.Slides.Add($n, 11)             # 11 = title only
        $slide.FollowMasterBackground = 0
        $slide.Background.Fill.Solid()
        $slide.Background.Fill.ForeColor.RGB = 16777215

        $title = $slide.Shapes.Title
        $title.TextFrame.TextRange.Text = $s.title
        $ttf = $title.TextFrame2
        $ttf.AutoSize = 0
        $ttf.WordWrap = -1
        $ttf.MarginLeft = 0; $ttf.MarginRight = 0; $ttf.MarginTop = 0; $ttf.MarginBottom = 0
        $ttf.TextRange.Font.Name = $FONT
        $ttf.TextRange.Font.Bold = -1
        $ttf.TextRange.Font.Fill.ForeColor.RGB = $dark
        $ttf.TextRange.ParagraphFormat.Alignment = 1
        $ttf.TextRange.ParagraphFormat.SpaceBefore = 0
        $ttf.TextRange.ParagraphFormat.SpaceAfter = 0
        if ($s.kind -eq "title") {
            $title.Left = 1.0 * $IN; $title.Top = 1.75 * $IN; $title.Width = 11.33 * $IN; $title.Height = 2.3 * $IN
            $ttf.VerticalAnchor = 4                   # bottom
            $ttf.TextRange.Font.Size = 38
        } else {
            $title.Left = 0.6 * $IN; $title.Top = 0.42 * $IN; $title.Width = 12.13 * $IN; $title.Height = 0.72 * $IN
            $ttf.VerticalAnchor = 3                   # middle
            $ttf.TextRange.Font.Size = 28
        }
        if ($title.TextFrame.TextRange.BoundHeight -gt $title.Height + 1) {
            $problems.Add("slide $n title: text $([math]::Round($title.TextFrame.TextRange.BoundHeight)) pt high, box $([math]::Round($title.Height)) pt")
        }

        foreach ($el in $s.elements) {
            if ($el.type -eq "text") {
                $shape = Add-TextBox $slide $el
                $bound = $shape.TextFrame.TextRange.BoundHeight
                if ($bound -gt $shape.Height + 1) {
                    $problems.Add("slide $n '$($el.name)': text $([math]::Round($bound)) pt high, box $([math]::Round($shape.Height)) pt")
                }
                if ($shape.Top + $bound -gt $SLIDE_H - 0.3 * $IN) {
                    $problems.Add("slide $n '$($el.name)': text ends at $([math]::Round(($shape.Top + $bound) / $IN, 2)) in, below the bottom margin")
                }
            } elseif ($el.type -eq "image") {
                $pic = $slide.Shapes.AddPicture($el.path, 0, -1, $el.x * $IN, $el.y * $IN, $el.w * $IN, $el.h * $IN)
                $pic.AlternativeText = $el.alt
                $pic.Name = "Figure"
            } elseif ($el.type -eq "table") {
                $shape = Add-Table $slide $el
                Write-Host ("  slide {0} table '{1}': ends at {2:N2} in" -f $n, $el.name, (($shape.Top + $shape.Height) / $IN))
            }
        }

        if ($s.number) {
            $num = $slide.Shapes.AddTextbox(1, 12.13 * $IN, 7.0 * $IN, 0.6 * $IN, 0.3 * $IN)
            $num.Name = "Slide number"
            $ntf = $num.TextFrame2
            $ntf.MarginLeft = 0; $ntf.MarginRight = 0; $ntf.MarginTop = 0; $ntf.MarginBottom = 0
            # a real slide-number field: it stays right when the slide is moved or pasted into another deck
            [void]$num.TextFrame.TextRange.InsertSlideNumber()
            $ntf.TextRange.Font.Name = $FONT
            $ntf.TextRange.Font.Size = 12
            $ntf.TextRange.Font.Fill.ForeColor.RGB = $grey
            $ntf.TextRange.ParagraphFormat.Alignment = 3
        }

        $notes = ([string]$s.notes) -replace "`n`n", "`r"
        $slide.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = $notes
    }

    try {
        $props = $pres.BuiltInDocumentProperties
        $prop = [System.__ComObject].InvokeMember("Item", [Reflection.BindingFlags]::GetProperty, $null, $props, @("Title"))
        [System.__ComObject].InvokeMember("Value", [Reflection.BindingFlags]::SetProperty, $null, $prop, @([string]$spec.title)) | Out-Null
    } catch { Write-Host "  (document title not set: $($_.Exception.Message))" }

    $pres.SaveAs($out, 24)                            # 24 = .pptx
    Write-Host "saved $out ($n slides)"

    if (-not $NoRender) {
        Get-ChildItem $renderDir -Filter "slide_*.png" | Remove-Item -Confirm:$false
        for ($i = 1; $i -le $pres.Slides.Count; $i++) {
            $png = Join-Path $renderDir ("slide_{0:D2}.png" -f $i)
            $pres.Slides($i).Export($png, "PNG", 1600, 900)
        }
        Write-Host "rendered $($pres.Slides.Count) slides to $renderDir"
    }

    $noNotes = 0
    for ($i = 1; $i -le $pres.Slides.Count; $i++) {
        if (-not $pres.Slides($i).NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text.Trim()) { $noNotes++ }
    }
    Write-Host "slides without notes: $noNotes"
    if ($problems.Count) { Write-Host "TEXT THAT DOES NOT FIT:"; $problems | ForEach-Object { Write-Host "  $_" } }
    else { Write-Host "all text fits its box" }
}
finally {
    if ($pres) { $pres.Close() }
    if (-not $wasRunning) { $app.Quit() }             # leave PowerPoint alone if it was already open
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null
    [GC]::Collect()
}
