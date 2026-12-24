#
# CSLAM reference values
#
lr150=6.54e-4
lu150=1.69e-4
lo150=4.69e-4

lr075=6.54e-4
lu075=1.69e-4
lo075=4.69e-4

file = 'all.txt' 
set terminal postscript eps enhanced color  "'Verdana,bold,14'" 

set out "mix-histogram.eps"

set size 2.25,3.3

set multiplot #layout 3,2

set boxwidth 0.75 absolute
set style fill solid 1.00 border -1
set style histogram cluster gap 1
set xtics nomirror rotate by -30 font ",20"
set yrange [-1.0:20]

set grid ytics lt -1 lw 1  mytics xtics
set grid
set xlabel " "

set size 2.2,0.9
set origin 0.0,2.45
set key outside horizontal font ",20"

#
# strings for lr
#
titleStringLow="Mixing diagnostics at resolution {/Symbol \104}{/Symbol \154} {/Symbol \273} 1.5{/Symbol \260}"
titleStringMed="Mixing diagnostics at resolution {/Symbol \104}{/Symbol \154} {/Symbol \273} 0.75{/Symbol \260}"

titleStringMin="Mixing diagnostics at resolution {/Symbol Dl}_m"
ylabelLow="l_i/l_i^{(un)}(CSLAM-CN5.5, {/Symbol \104}{/Symbol \154} {/Symbol \273} {/Symbol \104}{/Symbol \154}_m {/Symbol \273} 1.5{/Symbol \260})"
ylabelMed="l_i/l_i^{(un)}(CSLAM-CN5.5, {/Symbol \104}{/Symbol \154} {/Symbol \273} 1.5{/Symbol \260})"
ylabelHigh="l_i/l_i^{(un)}(CSLAM-CN5.5, {/Symbol \104}{/Symbol \154} {/Symbol \273} 1.5{/Symbol \260})"


set ylabel ylabelHigh font ",20"
set title titleStringLow font "Helvetica,32" offset 0,1
set boxwidth 0.3

plot file\
    using  (-0.17+$0):($26/lr150+$27/lu150+$28/lo150) with boxes lc rgb "red" t "l_r",\
 "" using  (-0.17+$0):($26/lr150+$27/lu150) with boxes  lc rgb "yellow" t "l_u'",\
 "" using  (-0.17+$0):($26/lr150):xtic(2) with boxes lc rgb "green" t "l_o",\
 "" using  ( 0.17+$0):($29/lr150+$30/lu150+$31/lo150) with boxes lc rgb "red" notitle,\
 "" using  ( 0.17+$0):($29/lr150+$30/lu150) with boxes  lc rgb "yellow" notitle,\
 "" using  ( 0.17+$0):($29/lr150) with boxes lc rgb "green" notitle,\
 "" using  ($0-0.161):((22)):($26) w labels right rotate by 90 offset 0,0.5  t '',\
 "" using   ($0+0.17):((22)):($29) w labels right rotate by 90 offset 0,0.5  t ''

set nokey

set origin 0.0,1.2
set size 2.2,1.0
set yrange [-1.0:6]
set title titleStringMed font "Helvetica,32" offset 0,1
set ylabel ylabelMed font ",20"

plot file\
    using  (-0.17+$0):($49/lr075+$50/lu075+$51/lo075) with boxes lc rgb "red" t "l_r",\
 "" using  (-0.17+$0):($49/lr075+$50/lu075) with boxes  lc rgb "yellow" t "l_u'",\
 "" using  (-0.17+$0):($49/lr075):xtic(2) with boxes lc rgb "green" t "l_o",\
 "" using  ( 0.17+$0):($52/lr075+$53/lu075+$54/lo075) with boxes lc rgb "red" notitle,\
 "" using  ( 0.17+$0):($52/lr075+$53/lu075) with boxes  lc rgb "yellow" notitle,\
 "" using  ( 0.17+$0):($52/lr075) with boxes lc rgb "green" notitle,\
 "" using  ($0-0.161):((22)):($49) w labels right rotate by 90 offset 0,0.5  t '',\
 "" using   ($0+0.17):((22)):($52) w labels right rotate by 90 offset 0,0.5  t ''

set origin 0.0,0.05
set size 2.2,1.0
set nokey
set title titleStringMin font "Helvetica,32" #{/Symbol \273}
set yrange [-1.0:12]
set ylabel ylabelLow font ",20"

plot file\
    using  (-0.17+$0):($72/lr150+$73/lu150+$74/lo150) with boxes lc rgb "red" t "l_r",\
 "" using  (-0.17+$0):($72/lr150+$73/lu150) with boxes  lc rgb "yellow" t "l_u'",\
 "" using  (-0.17+$0):($72/lr150):xtic(2) with boxes lc rgb "green" t "l_o",\
 "" using  ( 0.17+$0):($75/lr150+$76/lu150+$77/lo150) with boxes lc rgb "red" notitle,\
 "" using  ( 0.17+$0):($75/lr150+$76/lu150) with boxes  lc rgb "yellow" notitle,\
 "" using  ( 0.17+$0):($75/lr150) with boxes lc rgb "green" notitle,\
 "" using  ($0-0.161):((22)):($49) w labels right rotate by 90 offset 0,0.5  t '',\
 "" using   ($0+0.17):((22)):($52) w labels right rotate by 90 offset 0,0.5  t ''

set nomultiplot
